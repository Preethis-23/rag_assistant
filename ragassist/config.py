from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_dir: Path
    llm_gguf_path: Path
    embed_model_path: str
    chunk_chars: int = 1400
    chunk_overlap_chars: int = 200
    top_k: int = 8
    rerank_top_k: int = 6
    max_context_chars: int = 12000
    llm_max_tokens: int = 256
    llm_n_ctx: int = 4096
    llm_n_threads: int = 0
    llm_n_gpu_layers: int = 0


SETTINGS_FILENAME = "settings.json"


def _settings_path(app_dir: Path) -> Path:
    return app_dir / SETTINGS_FILENAME


def load_saved_settings(app_dir: Path) -> dict:
    p = _settings_path(app_dir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(*, app_dir: Path, llm_gguf_path: str, embed_model_path: str) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    p = _settings_path(app_dir)
    prev = load_saved_settings(app_dir)
    llm_path_clean = llm_gguf_path.strip()
    embed_path_clean = embed_model_path.strip()

    # Preserve any previously configured knobs; only default them if missing.
    llm_max_tokens = prev.get("llm_max_tokens", 256)
    llm_n_ctx = prev.get("llm_n_ctx", 4096)
    llm_n_threads = prev.get("llm_n_threads", 0)

    # Keep GPU layer choice stable once the user sets it.
    # If missing, default to 0 and let get_settings() auto-tune based on the actual GPU.
    prev_gpu_layers = prev.get("llm_n_gpu_layers", None)
    llm_n_gpu_layers = int(prev_gpu_layers) if prev_gpu_layers is not None else 0

    obj = {
        "llm_gguf_path": llm_path_clean,
        "embed_model_path": embed_path_clean,
        "llm_max_tokens": int(llm_max_tokens) if llm_max_tokens is not None else 256,
        "llm_n_ctx": int(llm_n_ctx) if llm_n_ctx is not None else 4096,
        "llm_n_threads": int(llm_n_threads) if llm_n_threads is not None else 0,
        "llm_n_gpu_layers": int(llm_n_gpu_layers),
    }
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def save_settings_full(
    *,
    app_dir: Path,
    llm_gguf_path: str,
    embed_model_path: str,
    llm_max_tokens: int,
    llm_n_ctx: int,
    llm_n_threads: int,
    llm_n_gpu_layers: int,
) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    p = _settings_path(app_dir)
    obj = {
        "llm_gguf_path": llm_gguf_path.strip(),
        "embed_model_path": embed_model_path.strip(),
        "llm_max_tokens": int(llm_max_tokens),
        "llm_n_ctx": int(llm_n_ctx),
        "llm_n_threads": int(llm_n_threads),
        "llm_n_gpu_layers": int(llm_n_gpu_layers),
    }
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _cuda_info() -> tuple[str, int] | None:
    """Return (device_name, total_vram_bytes) for CUDA GPU 0 if available."""
    # 1) Prefer torch when available (fast, no extra deps).
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return str(props.name), int(props.total_memory)
    except Exception:
        pass

    # 2) Fallback to NVML via nvidia-ml-py (works even if torch is CPU-only).
    try:
        from pynvml import (
            nvmlInit,
            nvmlShutdown,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetName,
            nvmlDeviceGetMemoryInfo,
        )

        nvmlInit()
        try:
            h = nvmlDeviceGetHandleByIndex(0)
            name = nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="ignore")
            mem = nvmlDeviceGetMemoryInfo(h)
            return str(name), int(mem.total)
        finally:
            try:
                nvmlShutdown()
            except Exception:
                pass
    except Exception:
        return None


def _auto_gpu_layers(*, model_path: Path, current_value: int) -> int:
    """Auto-select n_gpu_layers for llama.cpp based on VRAM and model size.

    Policy:
    - If user explicitly set a non-default value, keep it.
    - If CUDA isn't available, use 0.
    - If the model likely fits comfortably in VRAM, use -1 (offload all layers).
    - Otherwise choose a conservative partial offload.
    """
    if not model_path.exists():
        return 0

    info = _cuda_info()
    if info is None:
        return 0

    _name, vram_bytes = info
    vram_gb = vram_bytes / (1024 ** 3)

    try:
        model_gb = model_path.stat().st_size / (1024 ** 3)
    except Exception:
        model_gb = 0.0

    # If the model file itself fits with headroom, try full offload.
    # Headroom helps avoid OOM due to KV cache / CUDA buffers.
    if model_gb > 0 and vram_gb >= (model_gb + 1.0):
        return -1

    # Otherwise choose a tier. RTX 3050 laptops are often 4GB; desktops can be 6/8GB.
    if vram_gb >= 7.0:
        return 60
    if vram_gb >= 5.5:
        return 40
    if vram_gb >= 4.5:
        return 28
    return 20


def get_settings() -> Settings:
    root = Path(os.getenv("RAGASSIST_APP_DIR", Path.cwd() / ".ragassist")).resolve()
    root.mkdir(parents=True, exist_ok=True)

    saved = load_saved_settings(root)

    llm_gguf = os.getenv("RAGASSIST_LLM_GGUF", "").strip() or str(saved.get("llm_gguf_path", "")).strip()
    llm_gguf_path = Path(llm_gguf).expanduser().resolve() if llm_gguf else Path("")

    embed_model_path = os.getenv("RAGASSIST_EMBED_MODEL", "").strip() or str(saved.get("embed_model_path", "")).strip()

    llm_max_tokens = int(os.getenv("RAGASSIST_LLM_MAX_TOKENS", saved.get("llm_max_tokens", 256)) or 256)
    llm_n_ctx = int(os.getenv("RAGASSIST_LLM_N_CTX", saved.get("llm_n_ctx", 4096)) or 4096)
    llm_n_threads = int(os.getenv("RAGASSIST_LLM_N_THREADS", saved.get("llm_n_threads", 0)) or 0)
    # Only treat RAGASSIST_LLM_N_GPU_LAYERS as an explicit override if it is set.
    env_gpu_layers = os.getenv("RAGASSIST_LLM_N_GPU_LAYERS", "").strip()
    llm_n_gpu_layers = int(env_gpu_layers) if env_gpu_layers else int(saved.get("llm_n_gpu_layers", 0) or 0)

    # Auto-tune GPU layers when user hasn't explicitly overridden it.
    # We treat legacy defaults (0/20) as "auto" so existing users benefit without editing settings.
    if llm_gguf_path.exists() and not os.getenv("RAGASSIST_FORCE_CPU", "").strip() and not env_gpu_layers:
        if llm_n_gpu_layers in (0, 20):
            llm_n_gpu_layers = _auto_gpu_layers(model_path=llm_gguf_path, current_value=llm_n_gpu_layers)

    return Settings(
        app_dir=root,
        llm_gguf_path=llm_gguf_path,
        embed_model_path=embed_model_path,
        llm_max_tokens=llm_max_tokens,
        llm_n_ctx=llm_n_ctx,
        llm_n_threads=llm_n_threads,
        llm_n_gpu_layers=llm_n_gpu_layers,
    )
