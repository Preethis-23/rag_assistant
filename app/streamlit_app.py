from __future__ import annotations

import hashlib
import os
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

from ragassist.config import get_settings, save_settings, DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from ragassist.index import LocalIndex
from ragassist.learning import LocalLearner
from ragassist.llm import OllamaConfig, OllamaLlm
from ragassist.rag import RagEngine


# ---------------------------------------------------------------------------
# Engine loader
# ---------------------------------------------------------------------------

def _load_engine() -> RagEngine:
    s = get_settings()

    if not s.embed_model_path or not Path(s.embed_model_path).exists():
        raise FileNotFoundError("Embedding model folder not found.")
    embedder = SentenceTransformer(s.embed_model_path)

    index_dir = s.app_dir / "index"
    if not index_dir.exists():
        raise FileNotFoundError("No index found. Upload documents first.")
    index = LocalIndex.load(index_dir)

    llm = OllamaLlm(
        OllamaConfig(
            base_url=s.ollama_base_url,
            model=s.ollama_model,
            timeout=s.ollama_timeout,
            max_tokens=s.llm_max_tokens,
        )
    )

    # Warm up the embedder once
    try:
        embedder.encode(["warmup"], normalize_embeddings=True, show_progress_bar=False)
    except Exception:
        pass

    learner = LocalLearner(s.app_dir / "learning.json")
    return RagEngine(embedder=embedder, index=index, llm=llm, learner=learner)


# ---------------------------------------------------------------------------
# Ingest helper
# ---------------------------------------------------------------------------

def _ingest_files() -> None:
    from ragassist.ingest import ingest_paths
    import shutil

    s = get_settings()
    if not s.embed_model_path or not Path(s.embed_model_path).exists():
        st.info("Set the Embedding model path in settings to enable ingestion.")
        return

    uploaded = st.file_uploader(
        "Upload documents (PDF, DOCX, TXT, MD)",
        type=["pdf", "docx", "txt", "md", "log"],
        accept_multiple_files=True,
        key="uploader",
    )
    if not uploaded:
        return

    fingerprints: list[tuple[str, int, str]] = []
    tmp_dir = s.app_dir / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for uf in uploaded:
        raw = uf.getvalue()
        fingerprints.append((uf.name, len(raw), hashlib.sha256(raw).hexdigest()[:12]))

    prev = st.session_state.get("indexed_fingerprints")
    if prev == fingerprints and (s.app_dir / "index").exists():
        st.sidebar.success("Index ready ✓")
        return

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for uf in uploaded:
        out = tmp_dir / uf.name
        out.write_bytes(uf.getvalue())
        paths.append(out)

    st.info("Indexing uploaded files…")
    embedder = SentenceTransformer(s.embed_model_path)
    chunks = ingest_paths(paths, chunk_chars=s.chunk_chars, chunk_overlap_chars=s.chunk_overlap_chars)
    index = LocalIndex.build(chunks=chunks, embedder=embedder, show_progress_bar=False)
    index.save(s.app_dir / "index")
    st.session_state["indexed_fingerprints"] = fingerprints
    st.session_state.engine = None
    st.session_state.messages = []
    st.success(f"Indexed {len(paths)} file(s) — {len(chunks)} chunks")
    st.rerun()


# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Rag Assist | Offline AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=Outfit:wght@500;700&display=swap');

        :root {
            --bg: #0f172a;
            --sidebar-bg: #1e293b;
            --accent: #6366f1;
            --accent2: #a855f7;
            --text: #f8fafc;
            --muted: #94a3b8;
            --card: rgba(30, 41, 59, 0.75);
            --border: rgba(255,255,255,0.06);
        }

        .stApp { background: var(--bg); color: var(--text); font-family: 'Inter', sans-serif; }
        [data-testid="stSidebar"] { background: var(--sidebar-bg); border-right: 1px solid var(--border); }
        h1,h2,h3 { font-family: 'Outfit', sans-serif; font-weight: 700; letter-spacing: -0.02em; }

        .main-title {
            font-size: 2.8rem;
            background: linear-gradient(135deg, var(--accent), var(--accent2));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.25rem;
        }

        [data-testid="stChatMessage"] {
            background: var(--card) !important;
            border-radius: 14px !important;
            padding: 1.2rem 1.5rem !important;
            margin-bottom: 0.8rem !important;
            border: 1px solid var(--border);
            backdrop-filter: blur(10px);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stChatMessage"]:hover {
            transform: translateY(-2px);
            border-color: rgba(99,102,241,0.35);
        }

        .status-pill {
            display: inline-flex; align-items: center; gap: 6px;
            padding: 4px 12px; border-radius: 20px; font-size: 0.8rem;
            font-weight: 600; margin-bottom: 6px;
        }
        .pill-ok  { background: rgba(34,197,94,0.15); color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
        .pill-err { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
        .pill-warn{ background: rgba(234,179,8,0.15);  color: #facc15; border: 1px solid rgba(234,179,8,0.3); }

        .stButton>button {
            border-radius: 8px !important;
            background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
            color: white !important; border: none !important;
            font-weight: 600 !important; transition: all 0.25s ease !important;
            width: 100%;
        }
        .stButton>button:hover { box-shadow: 0 4px 18px rgba(99,102,241,0.45) !important; transform: scale(1.02) !important; }

        ::-webkit-scrollbar { width: 7px; }
        ::-webkit-scrollbar-track { background: var(--bg); }
        ::-webkit-scrollbar-thumb { background: #334155; border-radius: 8px; }
        ::-webkit-scrollbar-thumb:hover { background: #475569; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title">Rag Assist</h1>', unsafe_allow_html=True)
st.markdown(
    '<p style="color:#94a3b8;font-size:1.05rem;margin-top:-0.8rem;margin-bottom:2rem;">'
    'Offline · Private · Powered by Ollama</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

s = get_settings()

with st.sidebar:
    st.markdown('<h2 style="margin-top:0;">⚙️ Control Center</h2>', unsafe_allow_html=True)

    # --- Ollama status check (cached per session) ---
    if "ollama_status" not in st.session_state:
        st.session_state.ollama_status = None

    def _check_ollama() -> tuple[bool, str]:
        try:
            tmp_llm = OllamaLlm(OllamaConfig(base_url=s.ollama_base_url, model=s.ollama_model))
            return tmp_llm.health_check()
        except Exception as e:
            return False, str(e)

    col_status, col_refresh = st.columns([4, 1])
    with col_refresh:
        if st.button("↻", help="Re-check Ollama", key="btn_refresh_ollama"):
            st.session_state.ollama_status = _check_ollama()
    with col_status:
        if st.session_state.ollama_status is None:
            st.session_state.ollama_status = _check_ollama()
        ok, msg = st.session_state.ollama_status
        pill_cls = "pill-ok" if ok else "pill-err"
        icon = "●" if ok else "●"
        st.markdown(
            f'<div class="status-pill {pill_cls}">{icon} Ollama {"Online" if ok else "Offline"}</div>',
            unsafe_allow_html=True,
        )

    emb_ok = bool(s.embed_model_path) and Path(s.embed_model_path).exists()
    idx_ok = (s.app_dir / "index").exists()
    cols3 = st.columns(3)
    with cols3[0]:
        st.markdown(f"<div style='text-align:center'>{'🟢' if ok else '🔴'}<br><small>LLM</small></div>", unsafe_allow_html=True)
    with cols3[1]:
        st.markdown(f"<div style='text-align:center'>{'🟢' if emb_ok else '🔴'}<br><small>Embed</small></div>", unsafe_allow_html=True)
    with cols3[2]:
        st.markdown(f"<div style='text-align:center'>{'🟢' if idx_ok else '🔴'}<br><small>Index</small></div>", unsafe_allow_html=True)

    if idx_ok:
        idx_count = 0
        if st.session_state.get("engine") is not None:
            idx_count = len(st.session_state.engine.index.chunks)
        else:
            try:
                # Quick load to read length if engine not instantiated yet
                from ragassist.index import LocalIndex
                tmp_idx = LocalIndex.load(s.app_dir / "index")
                idx_count = len(tmp_idx.chunks)
            except Exception:
                pass
        st.markdown(
            f'<div style="text-align: center; margin-top: 10px;">'
            f'<div class="status-pill pill-ok">⚡ ChromaDB: {idx_count} chunks</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # --- Settings expander ---
    with st.expander("🧠 Model Settings", expanded=not ok or not emb_ok):
        st.caption("Configure your local Ollama model and embedding path.")

        # Show running ollama model hint
        if not ok:
            st.warning("Ollama not reachable. Run `ollama serve` in a terminal.")

        ollama_model_input = st.text_input(
            "Ollama model name",
            value=s.ollama_model,
            placeholder=DEFAULT_OLLAMA_MODEL,
            help="Model must be pulled in Ollama first (e.g. `ollama pull qwen2.5-coder:7b`)",
        )
        ollama_url_input = st.text_input(
            "Ollama server URL",
            value=s.ollama_base_url,
            placeholder=DEFAULT_OLLAMA_URL,
        )
        embed_path_input = st.text_input(
            "Embedding model folder",
            value=s.embed_model_path,
            placeholder=r"C:\Users\..\.ragassist\models\bge-small-en-v1.5",
            help="Path to a local sentence-transformers model folder",
        )

    with st.expander("⚡ Generation Settings", expanded=False):
        ollama_timeout_input = st.number_input(
            "Request timeout (seconds)",
            min_value=10, max_value=600,
            value=int(s.ollama_timeout),
            step=10,
        )
        llm_max_tokens_input = st.number_input(
            "Max output tokens",
            min_value=32, max_value=2048,
            value=int(s.llm_max_tokens),
            step=32,
        )

    col_save, col_clear = st.columns(2)
    with col_save:
        if st.button("💾 Save"):
            save_settings(
                app_dir=s.app_dir,
                ollama_base_url=ollama_url_input,
                ollama_model=ollama_model_input,
                ollama_timeout=int(ollama_timeout_input),
                llm_max_tokens=int(llm_max_tokens_input),
                embed_model_path=embed_path_input,
            )
            st.session_state.engine = None
            st.session_state.ollama_status = None
            st.rerun()
    with col_clear:
        if st.button("🗑 Reset"):
            save_settings(
                app_dir=s.app_dir,
                ollama_base_url=DEFAULT_OLLAMA_URL,
                ollama_model=DEFAULT_OLLAMA_MODEL,
                ollama_timeout=120,
                llm_max_tokens=512,
                embed_model_path="",
            )
            st.session_state.engine = None
            st.session_state.ollama_status = None
            st.rerun()

    st.markdown("---")
    _ingest_files()
    st.caption("💡 Try: *'Summarize the document'* or *'What skills does the applicant have?'*")


# ---------------------------------------------------------------------------
# Chat session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
    # Each message: {"role": "user"|"assistant", "content": str, "stats": dict|None}
if "engine" not in st.session_state:
    st.session_state.engine = None
if "pending_questions" not in st.session_state:
    st.session_state.pending_questions = []

# ---------------------------------------------------------------------------
# Engine initialization
# ---------------------------------------------------------------------------

s = get_settings()   # re-read after possible save
llm_ok = ok          # from Ollama status check above
emb_ok = bool(s.embed_model_path) and Path(s.embed_model_path).exists()
idx_ok = (s.app_dir / "index").exists()

engine: RagEngine | None = None
if llm_ok and emb_ok and idx_ok:
    if st.session_state.engine is None:
        with st.spinner("Loading models…"):
            try:
                st.session_state.engine = _load_engine()
            except Exception as e:
                st.error(f"Engine failed to load: {e}")
    engine = st.session_state.engine
elif not llm_ok:
    st.info(
        "🔴 **Ollama is not running.** Start it with `ollama serve` in a terminal, then click ↻ in the sidebar."
    )
elif not emb_ok:
    st.info("🟡 Set the **Embedding model folder** in the sidebar settings.")
elif not idx_ok:
    st.info("📄 Upload documents in the sidebar to get started.")

# ---------------------------------------------------------------------------
# Apply feedback
# ---------------------------------------------------------------------------

if engine is not None and "last_feedback" in st.session_state:
    helpful = bool(st.session_state.pop("last_feedback"))
    engine.learner.record_feedback(helpful=helpful)
    st.sidebar.success("Feedback saved — retrieval weights updated")

# ---------------------------------------------------------------------------
# Chat display — show all messages with persistent stats
# ---------------------------------------------------------------------------

for idx, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

        # Show stats in a clickable expander for assistant messages
        stats = m.get("stats")
        if m["role"] == "assistant" and stats:
            stat_parts: list[str] = []
            if stats.get("duration"):
                stat_parts.append(f"⏱ **{stats['duration']:.2f}s**")
            if stats.get("tok_per_sec"):
                stat_parts.append(f"⚡ **{stats['tok_per_sec']:.1f}** tok/s")
            if stats.get("completion_tokens"):
                stat_parts.append(f"📝 **{stats['completion_tokens']}** tokens")
            if stats.get("prompt_tokens"):
                stat_parts.append(f"📥 **{stats['prompt_tokens']}** prompt tokens")
            if stats.get("model"):
                stat_parts.append(f"🤖 {stats['model']}")

            if stat_parts:
                with st.expander("📊 Stats", expanded=False):
                    st.markdown("  ·  ".join(stat_parts))

            # Thumbs feedback (only on latest assistant message)
            if idx == len(st.session_state.messages) - 1:
                fb_cols = st.columns([1, 1, 8])
                with fb_cols[0]:
                    if st.button("👍", key=f"up_{idx}"):
                        st.session_state["last_feedback"] = True
                        st.rerun()
                with fb_cols[1]:
                    if st.button("👎", key=f"dn_{idx}"):
                        st.session_state["last_feedback"] = False
                        st.rerun()

# ---------------------------------------------------------------------------
# Chat input — queue messages so rapid sends don't get lost
# ---------------------------------------------------------------------------

prompt = st.chat_input("Ask a question about your documents…", disabled=(engine is None))
if prompt:
    # Add to pending queue
    st.session_state.pending_questions.append(prompt)

# Process ALL pending questions one by one
if st.session_state.pending_questions and engine is not None:
    while st.session_state.pending_questions:
        current_q = st.session_state.pending_questions.pop(0)

        # Show user message
        st.session_state.messages.append({"role": "user", "content": current_q, "stats": None})
        with st.chat_message("user"):
            st.markdown(current_q)

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                ans = engine.answer(question=current_q)

            st.markdown(ans.text)

            # Build stats dict for persistent storage
            msg_stats = {
                "duration": ans.duration_seconds,
                "tok_per_sec": ans.llm_tokens_per_second,
                "prompt_tokens": ans.llm_prompt_tokens,
                "completion_tokens": ans.llm_completion_tokens,
                "total_tokens": ans.llm_total_tokens,
                "model": ans.ollama_model,
            }

            # Show stats inline
            stat_parts: list[str] = []
            if ans.duration_seconds is not None:
                stat_parts.append(f"⏱ **{ans.duration_seconds:.2f}s**")
            if ans.llm_tokens_per_second is not None:
                stat_parts.append(f"⚡ **{ans.llm_tokens_per_second:.1f}** tok/s")
            if ans.llm_completion_tokens is not None:
                stat_parts.append(f"📝 **{ans.llm_completion_tokens}** tokens")
            if ans.ollama_model:
                stat_parts.append(f"🤖 {ans.ollama_model}")

            if stat_parts:
                with st.expander("📊 Stats", expanded=True):
                    st.markdown("  ·  ".join(stat_parts))

            # Thumbs feedback
            fb_cols = st.columns([1, 1, 8])
            with fb_cols[0]:
                if st.button("👍", key=f"up_{len(st.session_state.messages)}"):
                    st.session_state["last_feedback"] = True
                    st.rerun()
            with fb_cols[1]:
                if st.button("👎", key=f"dn_{len(st.session_state.messages)}"):
                    st.session_state["last_feedback"] = False
                    st.rerun()

        st.session_state.messages.append({"role": "assistant", "content": ans.text, "stats": msg_stats})

