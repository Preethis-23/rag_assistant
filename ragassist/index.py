from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import chromadb

from ragassist.types import Chunk, RetrievedChunk


def _tokenize(text: str) -> list[str]:
    """Fast, minimal tokenizer for BM25 — strips punctuation, lowercases."""
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if t]


class LocalIndex:
    def __init__(
        self,
        *,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        tokenizer=_tokenize,
        bm25: BM25Okapi,
        client: chromadb.PersistentClient | None = None,
        collection: chromadb.Collection | None = None,
    ) -> None:
        self.chunks = chunks
        # Store pre-normalized L2 embeddings
        self.embeddings = embeddings.astype(np.float32)
        self._tokenizer = tokenizer
        self._bm25 = bm25
        self._client = client
        self._collection = collection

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
            embedder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=show_progress_bar,
                batch_size=64,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )
        tokenized = [_tokenize(t) for t in texts]
        tokenized = [t if t else ["_empty_"] for t in tokenized]
        bm25 = BM25Okapi(tokenized)
        return cls(chunks=chunks, embeddings=embeddings, bm25=bm25)

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize persistent ChromaDB client
        client = chromadb.PersistentClient(path=str(dir_path))
        
        # Recreate the collection to ensure a clean overwrite
        try:
            client.delete_collection("document_chunks")
        except Exception:
            pass
            
        collection = client.create_collection(
            name="document_chunks", 
            metadata={"hnsw:space": "cosine"}
        )
        
        if self.chunks:
            # Batch inserts to handle large collections safely
            batch_size = 500
            for i in range(0, len(self.chunks), batch_size):
                batch_chunks = self.chunks[i : i + batch_size]
                batch_embs = self.embeddings[i : i + batch_size]
                
                ids = [c.chunk_id for c in batch_chunks]
                embeddings_list = batch_embs.tolist()
                documents = [c.text for c in batch_chunks]
                metadatas = [
                    {
                        "doc_id": c.doc_id,
                        "source_path": c.source_path,
                        "page_hint": c.page_hint or "",
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch_chunks
                ]
                
                collection.add(
                    ids=ids,
                    embeddings=embeddings_list,
                    documents=documents,
                    metadatas=metadatas,
                )
                
        self._client = client
        self._collection = collection

    def _rebuild_bm25(self) -> None:
        if not self.chunks:
            self._bm25 = BM25Okapi([[]])
            return
        tokenized = [_tokenize(c.text) for c in self.chunks]
        tokenized = [t if t else ["_empty_"] for t in tokenized]
        self._bm25 = BM25Okapi(tokenized)

    def upsert_chunks(
        self,
        *,
        chunks: list[Chunk],
        embedder: SentenceTransformer,
        dir_path: Path,
    ) -> int:
        """Incrementally upsert chunks for their source_paths into ChromaDB and in-memory BM25."""
        if not chunks:
            return 0

        dir_path.mkdir(parents=True, exist_ok=True)
        if self._client is None:
            self._client = chromadb.PersistentClient(path=str(dir_path))
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name="document_chunks",
                metadata={"hnsw:space": "cosine"},
            )

        # Remove old chunks belonging to the same source_path(s) so re-uploads are clean
        source_paths = {c.source_path for c in chunks}
        for sp in source_paths:
            try:
                self._collection.delete(where={"source_path": sp})
            except Exception:
                pass

        new_embs = np.asarray(
            embedder.encode(
                [c.text for c in chunks],
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=64,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )

        batch_size = 500
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            batch_embs = new_embs[i : i + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_embs.tolist(),
                documents=[c.text for c in batch_chunks],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "source_path": c.source_path,
                        "page_hint": c.page_hint or "",
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch_chunks
                ],
            )

        # Update in-memory chunks + embeddings + BM25
        kept_indices = [i for i, c in enumerate(self.chunks) if c.source_path not in source_paths]
        kept_chunks = [self.chunks[i] for i in kept_indices]
        if kept_indices and len(self.embeddings) > 0:
            kept_embs = self.embeddings[kept_indices]
            self.embeddings = np.vstack([kept_embs, new_embs]).astype(np.float32)
        else:
            self.embeddings = new_embs.astype(np.float32)
        self.chunks = kept_chunks + list(chunks)
        self._rebuild_bm25()
        return len(chunks)

    def delete_by_filename(self, *, filename: str, dir_path: Path) -> int:
        """Delete all chunks whose source_path ends with the given filename."""
        matching = [c for c in self.chunks if Path(c.source_path).name == filename]
        if not matching:
            return 0

        if self._client is None:
            self._client = chromadb.PersistentClient(path=str(dir_path))
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name="document_chunks",
                metadata={"hnsw:space": "cosine"},
            )

        for sp in {c.source_path for c in matching}:
            try:
                self._collection.delete(where={"source_path": sp})
            except Exception:
                pass

        kept_indices = [i for i, c in enumerate(self.chunks) if Path(c.source_path).name != filename]
        self.chunks = [self.chunks[i] for i in kept_indices]
        if kept_indices and len(self.embeddings) > 0:
            self.embeddings = self.embeddings[kept_indices].astype(np.float32)
        else:
            dim = self.embeddings.shape[1] if len(self.embeddings.shape) == 2 else 384
            self.embeddings = np.zeros((0, dim), dtype=np.float32)
        self._rebuild_bm25()
        return len(matching)

    @classmethod
    def load(cls, dir_path: Path) -> "LocalIndex":
        client = chromadb.PersistentClient(path=str(dir_path))
        collection = client.get_collection("document_chunks")
        
        # Retrieve all items from the collection
        data = collection.get(include=["documents", "embeddings", "metadatas"])
        
        chunks: list[Chunk] = []
        ids = data.get("ids") or []
        documents = data.get("documents")
        if documents is None:
            documents = []
        metadatas = data.get("metadatas")
        if metadatas is None:
            metadatas = []
        embeddings_list = data.get("embeddings")
        if embeddings_list is None:
            embeddings_list = []
        
        for idx in range(len(ids)):
            meta = metadatas[idx]
            chunks.append(
                Chunk(
                    chunk_id=ids[idx],
                    doc_id=meta.get("doc_id", ""),
                    source_path=meta.get("source_path", ""),
                    page_hint=meta.get("page_hint") or None,
                    text=documents[idx],
                    chunk_index=int(meta.get("chunk_index", 0)),
                )
            )
            
        if len(embeddings_list) > 0:
            embeddings = np.array(embeddings_list, dtype=np.float32)
        else:
            embeddings = np.zeros((0, 384), dtype=np.float32)
        
        # Normalize embeddings on load
        if len(embeddings) > 0:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms < 1e-9, 1.0, norms)
            embeddings = embeddings / norms

        texts = [c.text for c in chunks]
        tokenized = [_tokenize(t) for t in texts]
        tokenized = [t if t else ["_empty_"] for t in tokenized]
        bm25 = BM25Okapi(tokenized)
        
        return cls(
            chunks=chunks,
            embeddings=embeddings,
            bm25=bm25,
            client=client,
            collection=collection,
        )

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

        # Encode query as unit vector
        q_emb = np.asarray(
            embedder.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )[0]

        # Compute BM25 lexical scores across all chunks and clamp/normalize to [0, 1]
        bm25_raw = np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=np.float32)
        bm25_raw = np.maximum(bm25_raw, 0.0)
        bm25_max = float(bm25_raw.max()) if len(bm25_raw) > 0 else 0.0
        bm25_scores = bm25_raw / (bm25_max + 1e-9) if bm25_max > 0 else bm25_raw

        alpha = float(np.clip(alpha, 0.0, 1.0))

        # If ChromaDB collection is loaded, fuse ChromaDB dense candidates with top BM25 candidates
        if self._collection is not None:
            limit = min(len(self.chunks), max(top_k * 5, 20))
            results = self._collection.query(
                query_embeddings=[q_emb.tolist()],
                n_results=limit,
                include=["distances"],
            )

            retrieved_ids = results.get("ids", [[]])[0]
            distances = results.get("distances", [[]])[0]

            chunk_id_to_idx = {c.chunk_id: i for i, c in enumerate(self.chunks)}
            dense_scores: dict[int, float] = {}
            for i_res, cid in enumerate(retrieved_ids):
                if cid in chunk_id_to_idx:
                    dense_scores[chunk_id_to_idx[cid]] = float(1.0 - distances[i_res])

            # Also include top BM25 candidates so exact keyword matches aren't lost
            bm25_top_idx = np.argpartition(-bm25_scores, limit - 1)[:limit]
            candidate_indices = set(dense_scores.keys()) | set(bm25_top_idx.tolist())

            final_list: list[RetrievedChunk] = []
            for orig_idx in candidate_indices:
                if orig_idx in dense_scores:
                    vec_score = dense_scores[orig_idx]
                else:
                    vec_score = float(self.embeddings[orig_idx] @ q_emb)
                bm25_score = float(bm25_scores[orig_idx])
                score = alpha * vec_score + (1.0 - alpha) * bm25_score
                final_list.append(
                    RetrievedChunk(
                        chunk=self.chunks[orig_idx],
                        score=score,
                        bm25_score=bm25_score,
                        vec_score=vec_score,
                    )
                )

            final_list.sort(key=lambda rc: -rc.score)
            return final_list[:top_k]

        else:
            # Fallback to pure numpy similarity calculation if collection is not available
            vec_scores = self.embeddings @ q_emb
            scores = alpha * vec_scores + (1.0 - alpha) * bm25_scores

            k = min(top_k, len(scores))
            top_idx = np.argpartition(-scores, k - 1)[:k]
            top_idx = top_idx[np.argsort(-scores[top_idx])]

            return [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=float(scores[i]),
                    bm25_score=float(bm25_scores[i]),
                    vec_score=float(vec_scores[i]),
                )
                for i in top_idx.tolist()
            ]
