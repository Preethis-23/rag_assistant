from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ragassist.config import get_settings
from ragassist.llm import LlmConfig, LocalLlm


def _count_tokens(llm: LocalLlm, text: str) -> int:
    try:
        toks = llm._llama.tokenize(text.encode("utf-8"))  # type: ignore[attr-defined]
        return len(toks)
    except Exception:
        # Fallback heuristic if tokenizer API differs
        return max(1, len(text.split()))


def main() -> int:
    s = get_settings()
    if not (s.llm_gguf_path and s.llm_gguf_path.exists()):
        print("LLM GGUF not configured. Set it in the Streamlit sidebar first.")
        return 2

    print(f"Using model: {s.llm_gguf_path}")
    print(f"Configured n_gpu_layers: {s.llm_n_gpu_layers}")

    cfg = LlmConfig(
        model_path=s.llm_gguf_path,
        n_ctx=s.llm_n_ctx,
        n_threads=s.llm_n_threads,
        n_gpu_layers=s.llm_n_gpu_layers,
        temperature=0.1,
    )
    llm = LocalLlm(cfg)

    # Warmup
    llm.generate(system="", user="", max_tokens=1)

    system = "You are a concise assistant."
    user = "Answer in 2 lines: What are the key points in this text? Text: John Smith is a software engineer with Python and NLP experience."

    # Run a couple of trials and keep the best (warm cache).
    trials = 3
    max_tokens = 96
    best = None
    for _ in range(trials):
        t0 = perf_counter()
        try:
            llm._llama.reset_timings()  # type: ignore[attr-defined]
        except Exception:
            pass
        out = llm.generate(system=system, user=user, max_tokens=max_tokens).strip()
        t1 = perf_counter()
        dt = max(1e-6, t1 - t0)
        out_tokens = _count_tokens(llm, out)
        tps = out_tokens / dt
        best = (dt, out_tokens, tps, out) if best is None or dt < best[0] else best

    assert best is not None
    dt, out_tokens, tps, out = best

    # Rough estimates for typical app outputs
    for n in (32, 64, 96):
        est = n / max(tps, 1e-6)
        print(f"Estimated generation time for ~{n} tokens: {est:.2f}s")

    print("---")
    print(f"Best trial total time: {dt:.2f}s")
    print(f"Completion tokens (approx): {out_tokens}")
    print(f"Throughput (approx): {tps:.1f} tokens/sec")

    try:
        timings = llm._llama.timings()  # type: ignore[attr-defined]
        print("---")
        print("llama.cpp timings (includes prompt+gen stats if supported):")
        for k, v in timings.items():
            print(f"{k}: {v}")
    except Exception:
        pass
    print("---")
    print("Sample output:")
    print(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
