from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np

from ragassist.config import get_settings
from ragassist.index import LocalIndex
from ragassist.ingest import ingest_paths
from ragassist.learning import LocalLearner
from ragassist.llm import OllamaConfig, OllamaLlm
from ragassist.profiler import (
    ModelProfile,
    list_local_models,
    load_model_profile,
    profile_local_model,
    save_model_profile,
)
from ragassist.rag import RagEngine


# ---------------------------------------------------------------------------
# Structured JSON logging
# ---------------------------------------------------------------------------

class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "extra_data", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _configure_logging() -> logging.Logger:
    logger = logging.getLogger("ragassist.api")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = _configure_logging()


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".log"}


class _AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.embedder: SentenceTransformer | None = None
        self.index: LocalIndex | None = None
        self.llm: OllamaLlm | None = None
        self.learner: LocalLearner | None = None
        self.engine: RagEngine | None = None


state = _AppState()


def _init_engine() -> None:
    s = get_settings()
    if not s.embed_model_path or not Path(s.embed_model_path).exists():
        raise RuntimeError(f"Embedding model not found at '{s.embed_model_path}'")

    embedder = SentenceTransformer(s.embed_model_path)
    embedder.encode(["warmup"], normalize_embeddings=True, show_progress_bar=False)

    index_dir = s.app_dir / "index"
    try:
        index = LocalIndex.load(index_dir)
    except Exception:
        dim = int(embedder.get_sentence_embedding_dimension())
        index = LocalIndex(
            chunks=[],
            embeddings=np.zeros((0, dim), dtype=np.float32),
            bm25=BM25Okapi([["_empty_"]]),
        )

    saved_profile = load_model_profile(s.app_dir, s.ollama_model)
    llm = OllamaLlm(
        OllamaConfig(
            base_url=s.ollama_base_url,
            model=s.ollama_model,
            timeout=s.ollama_timeout,
            max_tokens=saved_profile.llm_max_tokens if saved_profile else s.llm_max_tokens,
            num_ctx=saved_profile.num_ctx if saved_profile else 2048,
            stop_tokens=tuple(saved_profile.stop_tokens) if saved_profile else ("<|im_end|>", "<|endoftext|>", "USER:", "ASSISTANT:"),
        )
    )
    learner = LocalLearner(s.app_dir / "learning.json")
    engine = RagEngine(embedder=embedder, index=index, llm=llm, learner=learner)

    state.embedder = embedder
    state.index = index
    state.llm = llm
    state.learner = learner
    state.engine = engine
    logger.info("Engine initialized", extra={"extra_data": {"chunks": len(index.chunks), "model": s.ollama_model}})


def _require_engine() -> RagEngine:
    if state.engine is None:
        _init_engine()
    assert state.engine is not None
    return state.engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        _init_engine()
    except Exception as exc:
        logger.warning("Startup engine init deferred", extra={"extra_data": {"error": str(exc)}})
    yield


app = FastAPI(
    title="RagAssist API",
    version="1.0.0",
    description="Offline-first hybrid RAG backend powered by ChromaDB, BM25, Sentence Transformers, and Ollama.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    ollama_ok: bool
    ollama_message: str
    embed_model_ok: bool
    indexed_chunks: int
    hybrid_alpha: float


class DocumentSummary(BaseModel):
    filename: str
    chunks: int


class DocumentListResponse(BaseModel):
    total_documents: int
    total_chunks: int
    documents: list[DocumentSummary]


class IngestResponse(BaseModel):
    ingested_files: list[str]
    chunks_added: int
    total_chunks: int
    duration_ms: float


class DeleteDocumentResponse(BaseModel):
    filename: str
    chunks_deleted: int
    total_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class CitationOut(BaseModel):
    chunk_id: str
    source: str
    page_hint: Optional[str] = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    refusal: bool
    citations: list[CitationOut]
    used_context_chars: int
    duration_seconds: Optional[float] = None
    tok_per_sec: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    model: Optional[str] = None


class FeedbackRequest(BaseModel):
    helpful: bool


class FeedbackResponse(BaseModel):
    alpha: float


class ModelProfileOut(BaseModel):
    model: str
    family: str
    parameter_size: str
    quantization: str
    tok_per_sec: float
    gpu_percent: Optional[int] = None
    tier: str
    num_ctx: int
    max_context_chars: int
    rerank_top_k: int
    llm_max_tokens: int
    stop_tokens: list[str]


class ModelsListResponse(BaseModel):
    active_model: str
    installed_models: list[str]
    active_profile: Optional[ModelProfileOut] = None


class ProfileModelRequest(BaseModel):
    model: Optional[str] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/health", response_model=HealthResponse)
def health() -> HealthResponse:
    s = get_settings()
    emb_ok = bool(s.embed_model_path) and Path(s.embed_model_path).exists()
    llm = state.llm or OllamaLlm(OllamaConfig(base_url=s.ollama_base_url, model=s.ollama_model))
    ollama_ok, ollama_msg = llm.health_check()
    chunks_count = len(state.index.chunks) if state.index is not None else 0
    alpha = state.learner.weights.alpha if state.learner is not None else 0.75

    return HealthResponse(
        status="ok" if (emb_ok and ollama_ok) else "degraded",
        ollama_ok=ollama_ok,
        ollama_message=ollama_msg,
        embed_model_ok=emb_ok,
        indexed_chunks=chunks_count,
        hybrid_alpha=alpha,
    )


@app.get("/api/v1/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    engine = _require_engine()
    counts = Counter(Path(c.source_path).name for c in engine.index.chunks if c.source_path)
    docs = [DocumentSummary(filename=name, chunks=cnt) for name, cnt in sorted(counts.items())]
    return DocumentListResponse(
        total_documents=len(docs),
        total_chunks=len(engine.index.chunks),
        documents=docs,
    )


@app.post("/api/v1/documents/ingest", response_model=IngestResponse)
async def ingest_documents(files: list[UploadFile] = File(...)) -> IngestResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    s = get_settings()
    engine = _require_engine()
    uploads_dir = s.app_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for uf in files:
        filename = Path(uf.filename or "").name
        if not filename:
            raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        dest = uploads_dir / filename
        dest.write_bytes(await uf.read())
        saved_paths.append(dest)

    t0 = time.monotonic()
    chunks = ingest_paths(
        saved_paths,
        chunk_chars=s.chunk_chars,
        chunk_overlap_chars=s.chunk_overlap_chars,
    )
    with state.lock:
        added = engine.index.upsert_chunks(
            chunks=chunks,
            embedder=engine.embedder,
            dir_path=s.app_dir / "index",
        )
    dt_ms = round((time.monotonic() - t0) * 1000, 2)
    logger.info(
        "Documents ingested",
        extra={"extra_data": {"files": [p.name for p in saved_paths], "chunks_added": added, "duration_ms": dt_ms}},
    )
    return IngestResponse(
        ingested_files=[p.name for p in saved_paths],
        chunks_added=added,
        total_chunks=len(engine.index.chunks),
        duration_ms=dt_ms,
    )


@app.delete("/api/v1/documents/{filename}", response_model=DeleteDocumentResponse)
def delete_document(filename: str) -> DeleteDocumentResponse:
    s = get_settings()
    engine = _require_engine()
    safe_name = Path(filename).name
    with state.lock:
        deleted = engine.index.delete_by_filename(filename=safe_name, dir_path=s.app_dir / "index")
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found in index.")

    upload_file = s.app_dir / "uploads" / safe_name
    if upload_file.exists():
        upload_file.unlink()

    logger.info("Document deleted", extra={"extra_data": {"filename": safe_name, "chunks_deleted": deleted}})
    return DeleteDocumentResponse(
        filename=safe_name,
        chunks_deleted=deleted,
        total_chunks=len(engine.index.chunks),
    )


@app.post("/api/v1/chat/query", response_model=QueryResponse)
def chat_query(req: QueryRequest) -> QueryResponse:
    engine = _require_engine()
    t0 = time.monotonic()
    ans = engine.answer(question=req.question)
    dt_ms = round((time.monotonic() - t0) * 1000, 2)
    logger.info(
        "Query answered",
        extra={
            "extra_data": {
                "duration_ms": dt_ms,
                "refusal": ans.refusal,
                "tok_per_sec": ans.llm_tokens_per_second,
                "citations": len(ans.citations),
            }
        },
    )
    return QueryResponse(
        answer=ans.text,
        refusal=ans.refusal,
        citations=[
            CitationOut(
                chunk_id=c.chunk_id,
                source=Path(c.source_path).name if c.source_path else "",
                page_hint=c.page_hint,
                snippet=c.text[:240],
            )
            for c in ans.citations
        ],
        used_context_chars=ans.used_context_chars,
        duration_seconds=ans.duration_seconds,
        tok_per_sec=ans.llm_tokens_per_second,
        prompt_tokens=ans.llm_prompt_tokens,
        completion_tokens=ans.llm_completion_tokens,
        model=ans.ollama_model,
    )


@app.post("/api/v1/chat/stream")
def chat_stream(req: QueryRequest) -> StreamingResponse:
    engine = _require_engine()

    def _event_stream() -> Iterator[str]:
        for event in engine.stream_answer(question=req.question):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@app.post("/api/v1/feedback", response_model=FeedbackResponse)
def record_feedback(req: FeedbackRequest) -> FeedbackResponse:
    engine = _require_engine()
    with state.lock:
        engine.learner.record_feedback(helpful=req.helpful)
        alpha = engine.learner.weights.alpha
    logger.info("Feedback recorded", extra={"extra_data": {"helpful": req.helpful, "alpha": alpha}})
    return FeedbackResponse(alpha=alpha)


@app.get("/api/v1/models", response_model=ModelsListResponse)
def get_models() -> ModelsListResponse:
    s = get_settings()
    active_model = state.llm.cfg.model if state.llm else s.ollama_model
    try:
        installed = list_local_models(s.ollama_base_url)
    except Exception:
        installed = []
    saved = load_model_profile(s.app_dir, active_model)
    return ModelsListResponse(
        active_model=active_model,
        installed_models=installed,
        active_profile=ModelProfileOut(**saved.__dict__) if saved else None,
    )


@app.post("/api/v1/models/profile", response_model=ModelProfileOut)
def run_model_profile(req: ProfileModelRequest) -> ModelProfileOut:
    s = get_settings()
    target_model = (req.model or (state.llm.cfg.model if state.llm else s.ollama_model)).strip()
    try:
        profile: ModelProfile = profile_local_model(
            base_url=s.ollama_base_url,
            model=target_model,
            timeout=min(s.ollama_timeout, 60),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    save_model_profile(s.app_dir, profile)

    with state.lock:
        new_llm = OllamaLlm(
            OllamaConfig(
                base_url=s.ollama_base_url,
                model=target_model,
                timeout=s.ollama_timeout,
                max_tokens=profile.llm_max_tokens,
                num_ctx=profile.num_ctx,
                stop_tokens=tuple(profile.stop_tokens),
            )
        )
        state.llm = new_llm
        if state.engine is not None:
            state.engine.llm = new_llm

    logger.info(
        "Model profiled offline",
        extra={
            "extra_data": {
                "model": profile.model,
                "tier": profile.tier,
                "tok_per_sec": profile.tok_per_sec,
                "num_ctx": profile.num_ctx,
            }
        },
    )
    return ModelProfileOut(**profile.__dict__)
