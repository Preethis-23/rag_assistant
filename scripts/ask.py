from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from sentence_transformers import SentenceTransformer

from ragassist.config import get_settings
from ragassist.index import LocalIndex
from ragassist.learning import LocalLearner
from ragassist.llm import LlmConfig, LocalLlm
from ragassist.rag import RagEngine


def main() -> int:
    ap = argparse.ArgumentParser(description="Ask a question using the local Rag Assist index")
    ap.add_argument("question", nargs="+", help="Your question")
    args = ap.parse_args()

    s = get_settings()
    embedder = SentenceTransformer(s.embed_model_path)
    index = LocalIndex.load(s.app_dir / "index")
    llm = LocalLlm(
        LlmConfig(
            model_path=s.llm_gguf_path,
            n_ctx=s.llm_n_ctx,
            n_threads=s.llm_n_threads,
            n_gpu_layers=s.llm_n_gpu_layers,
        )
    )
    learner = LocalLearner(s.app_dir / "learning.json")

    engine = RagEngine(embedder=embedder, index=index, llm=llm, learner=learner)
    q = " ".join(args.question)
    ans = engine.answer(question=q)
    print(ans.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
