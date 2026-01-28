from __future__ import annotations

from time import time
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ragassist.config import get_settings
from ragassist.ingest import chunk_text
from ragassist.index import LocalIndex
from sentence_transformers import SentenceTransformer
from ragassist.llm import LlmConfig, LocalLlm
from ragassist.learning import LocalLearner
from ragassist.rag import RagEngine


def main() -> int:
    s = get_settings()
    if not (s.llm_gguf_path and s.llm_gguf_path.exists()):
        print("GGUF not configured; skipping LLM-only latency test.")
        return 2

    embedder = SentenceTransformer(s.embed_model_path)

    text = (
        "John A. Smith\n"
        "Software Engineer\n"
        "Email: john.smith@example.com\n"
        "Phone: +1 (555) 123-4567\n"
        "Experience: 5 years at Acme Corp.\n"
        "Education: B.Sc. Computer Science\n"
        "Skills: Python, ML, NLP\n"
        "Summary: Experienced engineer.\n"
    )
    chunks = chunk_text(
        doc_id="d1",
        source_path="resume.txt",
        page_hint=None,
        text=text,
        chunk_chars=s.chunk_chars,
        chunk_overlap_chars=s.chunk_overlap_chars,
    )
    embedder.encode(["warmup"], normalize_embeddings=False, show_progress_bar=False)
    index = LocalIndex.build(chunks=chunks, embedder=embedder, show_progress_bar=False)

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

    for q in [
        "What is the applicant name?",
        "What is the applicant email?",
        "Summarize the document",
    ]:
        t0 = time()
        ans = engine.answer(question=q)
        t1 = time()
        print("Q:", q)
        print("A:", ans.text)
        print("Seconds:", round(t1 - t0, 2))
        print("---")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
