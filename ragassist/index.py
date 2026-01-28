from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from ragassist.types import Chunk, RetrievedChunk


def _tokenize(text: str) -> list[str]:
    # Simple, fast tokenizer for BM25.
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if t]


class LocalIndex:
    def __init__(
        self,
        *,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        tokenizer=_tokenize,
        bm25: BM25Okapi,
    ) -> None:
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32)
        self._emb_norms = np.linalg.norm(self.embeddings, axis=1) + 1e-9
        self._tokenizer = tokenizer
        self._bm25 = bm25

    @classmethod
    def build(
        cls,
        *,
        chunks: list[Chunk],
        embedder: SentenceTransformer,
        show_progress_bar: bool = False,
    ) -> "LocalIndex":
        if not chunks:
            dim = int(getattr(embedder, "get_sentence_embedding_dimension")())
            embeddings = np.zeros((0, dim), dtype=np.float32)
            bm25 = BM25Okapi([[]])
            return cls(chunks=[], embeddings=embeddings, bm25=bm25)

        texts = [c.text for c in chunks]
        embeddings = np.asarray(
            embedder.encode(texts, normalize_embeddings=False, show_progress_bar=show_progress_bar)
        )
        tokenized = [_tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized)
        return cls(chunks=chunks, embeddings=embeddings, bm25=bm25)

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        (dir_path / "chunks.jsonl").write_text(
            "\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in self.chunks),
            encoding="utf-8",
        )
        np.save(dir_path / "embeddings.npy", self.embeddings)

    @classmethod
    def load(cls, dir_path: Path) -> "LocalIndex":
        chunks: list[Chunk] = []
        for line in (dir_path / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            chunks.append(Chunk(**obj))
        embeddings = np.load(dir_path / "embeddings.npy")
        texts = [c.text for c in chunks]
        tokenized = [_tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized)
        return cls(chunks=chunks, embeddings=embeddings, bm25=bm25)

    def search(
        self,
        *,
        query: str,
        embedder: SentenceTransformer,
        top_k: int,
        alpha: float,
    ) -> list[RetrievedChunk]:
        if not self.chunks:
            return []

        q_emb = np.asarray(
            embedder.encode([query], normalize_embeddings=False, show_progress_bar=False)
        )[0].astype(np.float32)
        q_norm = np.linalg.norm(q_emb) + 1e-9

        # Cosine similarity.
        vec_scores = (self.embeddings @ q_emb) / (self._emb_norms * q_norm)

        bm25_scores = np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=np.float32)
        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / (bm25_scores.max() + 1e-9)

        # Blend.
        alpha = float(np.clip(alpha, 0.0, 1.0))
        scores = alpha * vec_scores + (1.0 - alpha) * bm25_scores

        idx = np.argpartition(-scores, min(top_k, len(scores)) - 1)[:top_k]
        idx = idx[np.argsort(-scores[idx])]

        results: list[RetrievedChunk] = []
        for i in idx.tolist():
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=float(scores[i]),
                    bm25_score=float(bm25_scores[i]),
                    vec_score=float(vec_scores[i]),
                )
            )
        return results
