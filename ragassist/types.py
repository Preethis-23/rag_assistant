from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source_path: str
    page_hint: str | None
    text: str
    chunk_index: int = 0  # position within the document for ordering


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25_score: float
    vec_score: float


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Chunk]
    used_context_chars: int
    refusal: bool
    duration_seconds: float | None = None
    llm_prompt_tokens: int | None = None
    llm_completion_tokens: int | None = None
    llm_total_tokens: int | None = None
    llm_tokens_per_second: float | None = None
    ollama_model: str | None = None
