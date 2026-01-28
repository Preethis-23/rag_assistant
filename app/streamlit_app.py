from __future__ import annotations

import os
from pathlib import Path
import hashlib

import streamlit as st
from sentence_transformers import SentenceTransformer

from ragassist.config import get_settings, save_settings
from ragassist.index import LocalIndex
from ragassist.learning import LocalLearner
from ragassist.llm import LlmConfig, LocalLlm
from ragassist.rag import RagEngine


def _load_engine() -> RagEngine:
    s = get_settings()

    if not s.embed_model_path or not Path(s.embed_model_path).exists():
        raise FileNotFoundError("Embedding model folder not found.")
    embedder = SentenceTransformer(s.embed_model_path)
    index_dir = s.app_dir / "index"
    if index_dir.exists():
        index = LocalIndex.load(index_dir)
    else:
        st.warning("No index found yet. Use the sidebar to ingest documents.")
        index = LocalIndex.build(chunks=[], embedder=embedder)

    if not str(s.llm_gguf_path) or not s.llm_gguf_path.exists():
        raise FileNotFoundError("LLM GGUF not found.")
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

    # Warm up encoders and LLM to avoid first-query latency spikes (runs once at load).
    try:
        embedder.encode(["warmup"], normalize_embeddings=False, show_progress_bar=False)
    except Exception:
        # best-effort
        pass

    if llm is not None:
        try:
            # tiny generation to initialize model internals
            llm.generate(system="", user="", max_tokens=1)
        except Exception:
            pass

    return engine


def _ingest_files() -> None:
    from ragassist.ingest import ingest_paths
    from ragassist.index import LocalIndex

    s = get_settings()
    if not s.embed_model_path or not Path(s.embed_model_path).exists():
        st.info("Set RAGASSIST_EMBED_MODEL (local embedding model folder) to enable ingestion/indexing.")
        return

    uploaded = st.file_uploader(
        "Upload documents (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt", "md", "log"],
        accept_multiple_files=True,
        key="uploader",
    )
    if not uploaded:
        return

    # Streamlit reruns on every interaction. Only rebuild the index when uploads change.
    fingerprints: list[tuple[str, int, str]] = []
    tmp_dir = s.app_dir / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for uf in uploaded:
        raw = uf.getvalue()
        out = tmp_dir / uf.name
        out.write_bytes(raw)
        paths.append(out)
        fingerprints.append((uf.name, len(raw), hashlib.sha256(raw).hexdigest()[:12]))

    prev = st.session_state.get("indexed_fingerprints")
    if prev == fingerprints and (s.app_dir / "index").exists():
        st.sidebar.success("Index ready")
        return

    st.info("Indexing uploaded files…")
    embedder = SentenceTransformer(s.embed_model_path)
    chunks = ingest_paths(paths, chunk_chars=s.chunk_chars, chunk_overlap_chars=s.chunk_overlap_chars)
    index = LocalIndex.build(chunks=chunks, embedder=embedder, show_progress_bar=False)
    index.save(s.app_dir / "index")
    st.session_state["indexed_fingerprints"] = fingerprints
    st.success(f"Indexed {len(paths)} file(s)")


st.set_page_config(page_title="Rag Assist", layout="wide")
st.title("Rag Assist — Offline RAG")

s = get_settings()
llm_ok = bool(str(s.llm_gguf_path)) and Path(s.llm_gguf_path).exists()
emb_ok = bool(s.embed_model_path) and Path(s.embed_model_path).exists()

with st.sidebar:
    st.header("Upload")
    st.caption("Upload documents, then ask questions.")

    with st.expander("Model setup (one-time)", expanded=not (llm_ok and emb_ok)):
        st.caption("Offline-by-design: provide local model paths.")
        llm_path_input = st.text_input(
            "LLM (.gguf) path",
            value=str(s.llm_gguf_path) if str(s.llm_gguf_path) else "",
            placeholder=r"C:\models\mistral-7b-instruct.Q4_K_M.gguf",
        )
        embed_path_input = st.text_input(
            "Embedding model folder",
            value=s.embed_model_path or "",
            placeholder=r"C:\Users\...\.ragassist\models\bge-small-en-v1.5",
        )

    with st.expander("Performance (optional)", expanded=False):
        # Best-effort CUDA info (helps confirm GPU is available).
        shown = False
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_gb = props.total_memory / (1024 ** 3)
                st.caption(f"CUDA (torch): {props.name} ({vram_gb:.1f} GB)")
                shown = True
        except Exception:
            pass

        if not shown:
            try:
                from pynvml import (
                    nvmlInit,
                    nvmlShutdown,
                    nvmlDeviceGetHandleByIndex,
                    nvmlDeviceGetName,
                    nvmlDeviceGetMemoryInfo,
                )

                nvmlInit()
                try:
                    h = nvmlDeviceGetHandleByIndex(0)
                    name = nvmlDeviceGetName(h)
                    if isinstance(name, bytes):
                        name = name.decode("utf-8", errors="ignore")
                    mem = nvmlDeviceGetMemoryInfo(h)
                    vram_gb = mem.total / (1024 ** 3)
                    st.caption(f"CUDA (NVML): {name} ({vram_gb:.1f} GB)")
                    shown = True
                finally:
                    try:
                        nvmlShutdown()
                    except Exception:
                        pass
            except Exception:
                pass

        if not shown:
            st.caption("CUDA: not detected (LLM will run on CPU unless llama.cpp GPU build is installed)")

        llm_n_ctx_input = st.number_input(
            "LLM context (n_ctx)",
            min_value=512,
            max_value=16384,
            value=int(s.llm_n_ctx),
            step=256,
        )
        llm_n_threads_input = st.number_input(
            "LLM CPU threads (0=auto)",
            min_value=0,
            max_value=128,
            value=int(s.llm_n_threads),
            step=1,
        )
        llm_n_gpu_layers_input = st.number_input(
            "LLM GPU layers (-1=all, 0=CPU)",
            min_value=-1,
            max_value=200,
            value=int(s.llm_n_gpu_layers),
            step=1,
        )
        llm_max_tokens_input = st.number_input(
            "Max output tokens",
            min_value=16,
            max_value=4096,
            value=int(s.llm_max_tokens),
            step=16,
        )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save"):
            # Persist full config (paths + performance knobs)
            from ragassist.config import save_settings_full

            save_settings_full(
                app_dir=s.app_dir,
                llm_gguf_path=llm_path_input,
                embed_model_path=embed_path_input,
                llm_max_tokens=int(llm_max_tokens_input),
                llm_n_ctx=int(llm_n_ctx_input),
                llm_n_threads=int(llm_n_threads_input),
                llm_n_gpu_layers=int(llm_n_gpu_layers_input),
            )
            st.session_state.engine = None
            st.rerun()
    with col2:
        if st.button("Clear"):
            from ragassist.config import save_settings_full

            save_settings_full(
                app_dir=s.app_dir,
                llm_gguf_path="",
                embed_model_path="",
                llm_max_tokens=256,
                llm_n_ctx=4096,
                llm_n_threads=0,
                llm_n_gpu_layers=0,
            )
            st.session_state.engine = None
            st.rerun()

    _ingest_files()

    st.caption("Tip: Ask 'Summarize the document' or 'What is the applicant name?'")


if "messages" not in st.session_state:
    st.session_state.messages = []  # {role, content}

# Lazy init engine
if "engine" not in st.session_state:
    st.session_state.engine = None

engine: RagEngine | None = None
if llm_ok and emb_ok:
    if st.session_state.engine is None:
        try:
            st.session_state.engine = _load_engine()
        except Exception as e:
            st.session_state.engine = None
            st.error(f"Engine failed to load: {e}")
    engine = st.session_state.engine
else:
    st.warning("Set model paths in the sidebar to enable chat + ingestion.")

# Apply feedback if present
if engine is not None and "last_feedback" in st.session_state:
    helpful = bool(st.session_state.pop("last_feedback"))
    engine.learner.record_feedback(helpful=helpful)
    st.sidebar.success("Saved feedback (updates retrieval weighting)")

# Render chat
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask a question about your documents", disabled=(engine is None))
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history_pairs: list[tuple[str, str]] = []
    # Convert to pairs for minimal context.
    last_user = None
    for m in st.session_state.messages:
        if m["role"] == "user":
            last_user = m["content"]
        elif m["role"] == "assistant" and last_user is not None:
            history_pairs.append((last_user, m["content"]))
            last_user = None

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            assert engine is not None
            ans = engine.answer(question=prompt, chat_history=history_pairs)
        st.markdown(ans.text)
        parts: list[str] = []
        if getattr(ans, "duration_seconds", None) is not None:
            parts.append(f"{ans.duration_seconds:.2f}s")
        if getattr(ans, "llm_tokens_per_second", None) is not None:
            parts.append(f"{ans.llm_tokens_per_second:.1f} tok/s")
        if getattr(ans, "llm_completion_tokens", None) is not None:
            parts.append(f"{ans.llm_completion_tokens} tok")
        if getattr(ans, "llm_gpu_layers", None) is not None:
            parts.append(f"gpu_layers={ans.llm_gpu_layers}")
        if getattr(ans, "llm_gpu_offload_supported", None) is not None:
            parts.append(f"gpu_offload={'yes' if ans.llm_gpu_offload_supported else 'no'}")
        if parts:
            st.caption(" • ".join(parts))

    st.session_state.messages.append({"role": "assistant", "content": ans.text})
