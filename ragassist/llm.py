from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import time
import site
from typing import Iterable

Llama = None  # type: ignore
llama_cpp = None  # type: ignore


def _iter_existing_dirs(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for p in paths:
        if not p:
            continue
        try:
            pp = os.path.abspath(p)
        except Exception:
            continue
        if pp in seen:
            continue
        if os.path.isdir(pp):
            out.append(pp)
            seen.add(pp)
    return out


def _configure_cuda_dll_paths() -> None:
    """Best-effort: add directories containing CUDA DLLs so llama.dll can load on Windows.

    This is needed for CUDA-enabled llama-cpp-python wheels which depend on
    cublas/cudart DLLs. We try:
    - CUDA toolkit env vars (CUDA_PATH)
    - Common toolkit install locations
    - pip-installed NVIDIA runtime packages (nvidia-cublas-cu12, nvidia-cuda-runtime-cu12)
    """
    dll_dirs: list[str] = []

    cuda_path = os.getenv("CUDA_PATH", "").strip()
    if cuda_path:
        dll_dirs.extend([os.path.join(cuda_path, "bin")])

    # Common locations
    dll_dirs.extend(
        [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
        ]
    )

    # pip packages from NVIDIA (ship DLLs under site-packages\nvidia\...\bin)
    try:
        for sp in site.getsitepackages():
            dll_dirs.extend(
                [
                    os.path.join(sp, "nvidia", "cublas", "bin"),
                    os.path.join(sp, "nvidia", "cuda_runtime", "bin"),
                ]
            )
    except Exception:
        pass

    existing = _iter_existing_dirs(dll_dirs)
    if not existing:
        return

    # Ensure Windows loader can find DLL dependencies.
    for d in existing:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass

    # Also prepend PATH for child processes / some loader edge cases.
    path = os.environ.get("PATH", "")
    for d in existing:
        if d.lower() not in path.lower():
            path = d + os.pathsep + path
    os.environ["PATH"] = path


@dataclass(frozen=True)
class LlmConfig:
    model_path: Path
    n_ctx: int = 4096
    n_threads: int = 8
    n_gpu_layers: int = 0
    temperature: float = 0.1


class LocalLlm:
    def __init__(self, cfg: LlmConfig) -> None:
        self.cfg = cfg
        self.last_usage: dict[str, int] | None = None
        self.last_duration_seconds: float | None = None
        # Import llama_cpp lazily so we can set DLL search paths first on Windows.
        global Llama, llama_cpp
        _configure_cuda_dll_paths()
        import llama_cpp as _llama_cpp
        from llama_cpp import Llama as _Llama

        llama_cpp = _llama_cpp
        Llama = _Llama

        self.gpu_offload_supported: bool | None = None
        try:
            self.gpu_offload_supported = bool(getattr(llama_cpp, "llama_supports_gpu_offload")())
        except Exception:
            self.gpu_offload_supported = None

        if not cfg.model_path.exists():
            raise FileNotFoundError(
                f"LLM GGUF not found at {cfg.model_path}. Set RAGASSIST_LLM_GGUF env var."
            )
        n_threads = cfg.n_threads
        if n_threads <= 0:
            n_threads = max(1, (os.cpu_count() or 8) - 1)

        self._llama = Llama(
            model_path=str(cfg.model_path),
            n_ctx=cfg.n_ctx,
            n_threads=n_threads,
            n_gpu_layers=cfg.n_gpu_layers,
            logits_all=False,
            verbose=False,
        )

    def generate(self, *, system: str, user: str, max_tokens: int = 512) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        t0 = time.time()
        out = self._llama.create_chat_completion(
            messages=messages,
            temperature=self.cfg.temperature,
            max_tokens=max_tokens,
        )
        t1 = time.time()
        self.last_duration_seconds = t1 - t0

        usage = out.get("usage") if isinstance(out, dict) else None
        if isinstance(usage, dict):
            # usage typically contains prompt_tokens, completion_tokens, total_tokens
            self.last_usage = {k: int(v) for k, v in usage.items() if isinstance(v, (int, float))}
        else:
            self.last_usage = None

        return out["choices"][0]["message"]["content"]
