from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_dir: Path
    # Ollama backend
    ollama_base_url: str
    ollama_model: str
    ollama_timeout: int
    # Embedding
    embed_model_path: str = ""
    # Retrieval
    chunk_chars: int = 1400
    chunk_overlap_chars: int = 200
    top_k: int = 10
    rerank_top_k: int = 6
    max_context_chars: int = 6000
    # Generation
    llm_max_tokens: int = 512


SETTINGS_FILENAME = "settings.json"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA_TIMEOUT = 120


def _settings_path(app_dir: Path) -> Path:
    return app_dir / SETTINGS_FILENAME


def load_saved_settings(app_dir: Path) -> dict:
    p = _settings_path(app_dir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(
    *,
    app_dir: Path,
    ollama_base_url: str,
    ollama_model: str,
    ollama_timeout: int,
    llm_max_tokens: int,
    embed_model_path: str,
) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    p = _settings_path(app_dir)
    obj = {
        "ollama_base_url": ollama_base_url.strip() or DEFAULT_OLLAMA_URL,
        "ollama_model": ollama_model.strip() or DEFAULT_OLLAMA_MODEL,
        "ollama_timeout": int(ollama_timeout),
        "llm_max_tokens": int(llm_max_tokens),
        "embed_model_path": embed_model_path.strip(),
    }
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def get_settings() -> Settings:
    root = Path(os.getenv("RAGASSIST_APP_DIR", Path.cwd() / ".ragassist")).resolve()
    root.mkdir(parents=True, exist_ok=True)

    saved = load_saved_settings(root)

    ollama_base_url = (
        os.getenv("RAGASSIST_OLLAMA_URL", "").strip()
        or str(saved.get("ollama_base_url", "")).strip()
        or DEFAULT_OLLAMA_URL
    )
    ollama_model = (
        os.getenv("RAGASSIST_OLLAMA_MODEL", "").strip()
        or str(saved.get("ollama_model", "")).strip()
        or DEFAULT_OLLAMA_MODEL
    )
    ollama_timeout = int(
        os.getenv("RAGASSIST_OLLAMA_TIMEOUT", saved.get("ollama_timeout", DEFAULT_OLLAMA_TIMEOUT)) or DEFAULT_OLLAMA_TIMEOUT
    )
    llm_max_tokens = int(
        os.getenv("RAGASSIST_LLM_MAX_TOKENS", saved.get("llm_max_tokens", 512)) or 512
    )
    embed_model_path = (
        os.getenv("RAGASSIST_EMBED_MODEL", "").strip()
        or str(saved.get("embed_model_path", "")).strip()
    )

    return Settings(
        app_dir=root,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        ollama_timeout=ollama_timeout,
        llm_max_tokens=llm_max_tokens,
        embed_model_path=embed_model_path,
    )
