from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path


PROFILE_FILENAME = "model_profile.json"


@dataclass(frozen=True)
class ModelProfile:
    model: str
    family: str
    parameter_size: str
    quantization: str
    tok_per_sec: float
    gpu_percent: int | None
    tier: str  # "fast" | "balanced" | "compact"
    num_ctx: int
    max_context_chars: int
    rerank_top_k: int
    llm_max_tokens: int
    stop_tokens: list[str]


def select_stop_tokens(family: str, model: str) -> list[str]:
    """Return appropriate stop sequences for the detected model family."""
    key = f"{family} {model}".lower()
    if "llama" in key:
        return ["<|eot_id|>", "<|end_of_text|>", "USER:", "ASSISTANT:"]
    if "gemma" in key:
        return ["<end_of_turn>", "<eos>", "USER:", "ASSISTANT:"]
    if "mistral" in key or "mixtral" in key or "phi" in key:
        return ["</s>", "<|endoftext|>", "USER:", "ASSISTANT:"]
    # Default (Qwen / ChatML / generic)
    return ["<|im_end|>", "<|endoftext|>", "USER:", "ASSISTANT:"]


def recommend_profile_from_metrics(
    *,
    model: str,
    family: str,
    parameter_size: str,
    quantization: str,
    tok_per_sec: float,
    gpu_percent: int | None,
) -> ModelProfile:
    """Compute optimal context and generation parameters from offline benchmark metrics."""
    if tok_per_sec >= 15.0:
        tier = "fast"
        num_ctx = 4096
        max_context_chars = 10000
        rerank_top_k = 8
        llm_max_tokens = 768
    elif tok_per_sec >= 5.0:
        tier = "balanced"
        num_ctx = 2048
        max_context_chars = 6000
        rerank_top_k = 6
        llm_max_tokens = 512
    else:
        tier = "compact"
        num_ctx = 1536
        max_context_chars = 4000
        rerank_top_k = 4
        llm_max_tokens = 320

    return ModelProfile(
        model=model,
        family=family,
        parameter_size=parameter_size,
        quantization=quantization,
        tok_per_sec=round(tok_per_sec, 1),
        gpu_percent=gpu_percent,
        tier=tier,
        num_ctx=num_ctx,
        max_context_chars=max_context_chars,
        rerank_top_k=rerank_top_k,
        llm_max_tokens=llm_max_tokens,
        stop_tokens=select_stop_tokens(family, model),
    )


def list_local_models(base_url: str, timeout: int = 5) -> list[str]:
    """List locally installed Ollama models via /api/tags (offline)."""
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m.get("name", "") for m in data.get("models", []) if m.get("name")]


def inspect_model(base_url: str, model: str, timeout: int = 5) -> tuple[str, str, str]:
    """Query /api/show locally for (family, parameter_size, quantization_level)."""
    url = f"{base_url.rstrip('/')}/api/show"
    payload = json.dumps({"name": model}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        details = data.get("details", {}) or {}
        family = str(details.get("family") or "unknown")
        param_size = str(details.get("parameter_size") or "unknown")
        quant = str(details.get("quantization_level") or "unknown")
        return family, param_size, quant
    except Exception:
        return "unknown", "unknown", "unknown"


def _get_gpu_percent(base_url: str, model: str) -> int | None:
    try:
        url = f"{base_url.rstrip('/')}/api/ps"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            if model in m.get("name", ""):
                size = m.get("size", 0)
                vram = m.get("size_vram", 0)
                if size > 0:
                    return round((vram / size) * 100)
    except Exception:
        pass
    return None


def profile_local_model(*, base_url: str, model: str, timeout: int = 30) -> ModelProfile:
    """Benchmark the connected local Ollama model offline and return recommended settings."""
    family, param_size, quant = inspect_model(base_url, model)

    chat_url = f"{base_url.rstrip('/')}/api/chat"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK in one sentence."}],
            "stream": False,
            "options": {"num_predict": 16, "num_ctx": 2048, "temperature": 0.1},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        chat_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to benchmark model '{model}': {e.reason}") from e
    wall = max(time.monotonic() - t0, 1e-3)

    eval_count = int(data.get("eval_count") or 1)
    eval_ns = int(data.get("eval_duration") or 0)
    tok_per_sec = (eval_count / (eval_ns / 1_000_000_000)) if eval_ns > 0 else (eval_count / wall)
    gpu_pct = _get_gpu_percent(base_url, model)

    return recommend_profile_from_metrics(
        model=model,
        family=family,
        parameter_size=param_size,
        quantization=quant,
        tok_per_sec=tok_per_sec,
        gpu_percent=gpu_pct,
    )


def save_model_profile(app_dir: Path, profile: ModelProfile) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / PROFILE_FILENAME).write_text(
        json.dumps(asdict(profile), indent=2),
        encoding="utf-8",
    )


def load_model_profile(app_dir: Path, model: str | None = None) -> ModelProfile | None:
    p = app_dir / PROFILE_FILENAME
    if not p.exists():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        prof = ModelProfile(**obj)
        if model and prof.model != model:
            return None
        return prof
    except Exception:
        return None
