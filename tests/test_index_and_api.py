from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

import api.main as api_main
from ragassist.index import LocalIndex
from ragassist.learning import LocalLearner
from ragassist.rag import RagEngine
from ragassist.types import Chunk


class _MockEmbedder:
    """Fast deterministic embedder for unit tests (no model download or GPU needed)."""

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts: list[str], **_kwargs) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            v = np.array(
                [
                    1.0 if "python" in low or "fastapi" in low else 0.1,
                    1.0 if "chromadb" in low or "vector" in low else 0.1,
                    1.0 if "email" in low or "@" in low else 0.1,
                    0.5,
                ],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


class _MockLlm:
    class cfg:
        model = "mock-qwen2.5:3b"

    def __init__(self) -> None:
        self.last_usage = {
            "prompt_tokens": 50,
            "completion_tokens": 12,
            "total_tokens": 62,
            "tok_per_sec": 10.0,
        }

    def health_check(self) -> tuple[bool, str]:
        return True, "mock ok"

    def generate(self, *, system: str, user: str, max_tokens: int | None = None) -> str:
        return "Mocked RAG answer based on local sources."

    def stream_generate(self, *, system: str, user: str, max_tokens: int | None = None):
        for tok in ["Mocked ", "streamed ", "answer."]:
            yield tok


def test_local_index_chromadb_upsert_search_delete(tmp_path: Path) -> None:
    embedder = _MockEmbedder()
    chunks = [
        Chunk(
            chunk_id="c1",
            doc_id="d1",
            source_path=str(tmp_path / "doc_a.txt"),
            page_hint=None,
            text="Python FastAPI backend engineer",
            chunk_index=0,
        ),
        Chunk(
            chunk_id="c2",
            doc_id="d2",
            source_path=str(tmp_path / "doc_b.txt"),
            page_hint=None,
            text="ChromaDB vector database storage",
            chunk_index=0,
        ),
    ]
    index = LocalIndex.build(chunks=chunks, embedder=embedder)  # type: ignore[arg-type]
    index_dir = tmp_path / "chroma_idx"
    index.save(index_dir)

    loaded = LocalIndex.load(index_dir)
    assert len(loaded.chunks) == 2

    res = loaded.search(query="ChromaDB vector", embedder=embedder, top_k=2, alpha=0.65)  # type: ignore[arg-type]
    assert len(res) == 2
    assert res[0].chunk.chunk_id == "c2"
    assert 0.0 <= res[0].bm25_score <= 1.0

    # Incremental upsert
    new_chunk = Chunk(
        chunk_id="c3",
        doc_id="d3",
        source_path=str(tmp_path / "doc_c.txt"),
        page_hint=None,
        text="Contact email: test@example.com",
        chunk_index=0,
    )
    added = loaded.upsert_chunks(chunks=[new_chunk], embedder=embedder, dir_path=index_dir)  # type: ignore[arg-type]
    assert added == 1
    assert len(loaded.chunks) == 3

    # Delete by filename
    deleted = loaded.delete_by_filename(filename="doc_c.txt", dir_path=index_dir)
    assert deleted == 1
    assert len(loaded.chunks) == 2


def test_fastapi_endpoints_with_mocked_engine(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RAGASSIST_APP_DIR", str(tmp_path))

    embedder = _MockEmbedder()
    chunks = [
        Chunk(
            chunk_id="c1",
            doc_id="d1",
            source_path=str(tmp_path / "uploads" / "resume.txt"),
            page_hint=None,
            text="Alice Smith\nEmail: alice@example.com\nSkills: Python, FastAPI",
            chunk_index=0,
        )
    ]
    index = LocalIndex.build(chunks=chunks, embedder=embedder)  # type: ignore[arg-type]
    index.save(tmp_path / "index")

    llm = _MockLlm()
    learner = LocalLearner(tmp_path / "learning.json")
    engine = RagEngine(embedder=embedder, index=index, llm=llm, learner=learner)  # type: ignore[arg-type]

    monkeypatch.setattr(api_main, "_init_engine", lambda: None)
    api_main.state.embedder = embedder  # type: ignore[assignment]
    api_main.state.index = index
    api_main.state.llm = llm  # type: ignore[assignment]
    api_main.state.learner = learner
    api_main.state.engine = engine

    with TestClient(api_main.app) as client:
        docs_r = client.get("/api/v1/documents")
        assert docs_r.status_code == 200
        assert docs_r.json()["total_chunks"] == 1

        fast_q = client.post("/api/v1/chat/query", json={"question": "What is the candidate email?"})
        assert fast_q.status_code == 200
        assert fast_q.json()["answer"] == "alice@example.com"
        assert len(fast_q.json()["citations"]) == 1

        llm_q = client.post("/api/v1/chat/query", json={"question": "Summarize the candidate profile"})
        assert llm_q.status_code == 200
        assert "Mocked RAG answer" in llm_q.json()["answer"]
        assert llm_q.json()["tok_per_sec"] == 10.0

        with client.stream("POST", "/api/v1/chat/stream", json={"question": "Summarize skills"}) as stream_r:
            assert stream_r.status_code == 200
            events = [json.loads(ln[6:]) for ln in stream_r.iter_lines() if ln.startswith("data: ")]
        assert [e["type"] for e in events][0] == "meta"
        assert [e["type"] for e in events][-1] == "done"

        fb = client.post("/api/v1/feedback", json={"helpful": True})
        assert fb.status_code == 200
        assert fb.json()["alpha"] == 0.77
