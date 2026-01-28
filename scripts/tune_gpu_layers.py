from __future__ import annotations

import gc
import sys
from pathlib import Path
from time import perf_counter

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ragassist.config import get_settings, save_settings_full
from ragassist.llm import LlmConfig, LocalLlm


def _count_tokens(llm: LocalLlm, text: str) -> int:
    try:
        toks = llm._llama.tokenize(text.encode("utf-8"))  # type: ignore[attr-defined]
        return len(toks)
    except Exception:
        return max(1, len(text.split()))


def _trial(n_gpu_layers: int) -> tuple[float, float, str] | None:
    s = get_settings()
    if not (s.llm_gguf_path and s.llm_gguf_path.exists()):
        print("LLM GGUF not configured. Set it in Streamlit first.")
        return None

    cfg = LlmConfig(
        model_path=s.llm_gguf_path,
        n_ctx=256,
        n_threads=max(1, s.llm_n_threads or 4),
        n_gpu_layers=n_gpu_layers,
        temperature=0.1,
    )

    # Keep the prompt constant across trials.
    system = "You are concise."
    user = "In 2 lines, summarize: John Smith is a software engineer with Python and NLP experience."

    t0 = perf_counter()
    llm = LocalLlm(cfg)

    # warmup
    llm.generate(system="", user="", max_tokens=1)

    out = llm.generate(system=system, user=user, max_tokens=64).strip()
    t1 = perf_counter()

    dt = max(1e-6, t1 - t0)
    toks = _count_tokens(llm, out)
    tps = toks / dt

    # Free llama.cpp resources before the next trial.
    del llm
    gc.collect()

    return dt, tps, out


def main() -> int:
    # Values to try for a 6GB RTX 3050. Higher can be faster but may OOM.
    candidates = [0, 10, 20, 30, 35, 40, 50, 60]

    best_layers = None
    best_tps = -1.0

    print("Tuning n_gpu_layers (higher usually faster until OOM)…")
    for layers in candidates:
        try:
            res = _trial(layers)
            if res is None:
                return 2
            dt, tps, _ = res
            print(f"layers={layers:>2}  total={dt:>6.2f}s  throughput={tps:>6.1f} tok/s")
            if tps > best_tps:
                best_tps = tps
                best_layers = layers
        except Exception as e:
            print(f"layers={layers:>2}  FAILED: {type(e).__name__}: {e}")

    if best_layers is None:
        print("No working GPU layer setting found.")
        return 1

    s = get_settings()
    save_settings_full(
        app_dir=s.app_dir,
        llm_gguf_path=str(s.llm_gguf_path),
        embed_model_path=str(s.embed_model_path),
        llm_max_tokens=s.llm_max_tokens,
        llm_n_ctx=s.llm_n_ctx,
        llm_n_threads=s.llm_n_threads,
        llm_n_gpu_layers=int(best_layers),
    )
    print("---")
    print(f"Best n_gpu_layers = {best_layers} (throughput ~{best_tps:.1f} tok/s)")
    print(f"Saved into: {s.app_dir / 'settings.json'}")
    print("Restart Streamlit to apply.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
