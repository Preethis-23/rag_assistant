from __future__ import annotations

import argparse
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
        return max(1, len(text.split()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, required=True)
    args = ap.parse_args()

    s = get_settings()
    if not (s.llm_gguf_path and s.llm_gguf_path.exists()):
        print("ERR: GGUF not configured")
        return 2

    cfg = LlmConfig(
        model_path=s.llm_gguf_path,
        n_ctx=256,
        n_threads=max(1, s.llm_n_threads or 4),
        n_gpu_layers=int(args.layers),
        temperature=0.1,
    )

    system = "You are concise."
    user = "In 2 lines, summarize: John Smith is a software engineer with Python and NLP experience."

    t0 = perf_counter()
    llm = LocalLlm(cfg)
    llm.generate(system="", user="", max_tokens=1)
    out = llm.generate(system=system, user=user, max_tokens=64).strip()
    t1 = perf_counter()

    dt = max(1e-6, t1 - t0)
    toks = _count_tokens(llm, out)
    tps = toks / dt

    print(f"OK layers={args.layers} total={dt:.3f} tps={tps:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
