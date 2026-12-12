from __future__ import annotations

import hashlib
import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from ragassist.types import Chunk


def _stable_id(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def load_text_from_file(path: Path) -> list[tuple[str, str | None]]:
    """Returns list of (text, page_hint)."""
    suffix = path.suffix.lower()

    if suffix in {".txt", ".md", ".log"}:
        return [(path.read_text(encoding="utf-8", errors="ignore"), None)]

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        out: list[tuple[str, str | None]] = []
        for i, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            txt = txt.strip()
            if txt:
                out.append((txt, f"page {i}"))
        return out

    if suffix == ".docx":
        doc = Document(str(path))
        paras = [p.text for p in doc.paragraphs if (p.text or "").strip()]
        text = "\n".join(paras)
        return [(text, None)]

    raise ValueError(f"Unsupported file type: {suffix}")


_ws_re = re.compile(r"\s+")

# Common PDF icon/symbol artifacts that pypdf extracts as garbage text.
# These appear before emails (envelope), phones (handset), links (globe), etc.
_PDF_ICON_ARTIFACTS = re.compile(
    r"(?:/envel(?:ope)?|/phone|/globe|/link|/at)\s*(?=[\w@.+\-])",
    re.IGNORECASE,
)
# Unicode symbols that PDF fonts sometimes map to junk codepoints
_PDF_JUNK_CHARS = re.compile(r"[\uf000-\uf0ff\ue000-\uf8ff]")


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip PDF icon artifacts that garble emails/phones
    text = _PDF_ICON_ARTIFACTS.sub("", text)
    text = _PDF_JUNK_CHARS.sub("", text)

    # Preserve line boundaries so downstream extractors can use resume headers.
    lines: list[str] = []
    for line in text.split("\n"):
        line = _ws_re.sub(" ", line).strip()
        lines.append(line)

    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def chunk_text(
    *,
    doc_id: str,
    source_path: str,
    page_hint: str | None,
    text: str,
    chunk_chars: int,
    chunk_overlap_chars: int,
) -> list[Chunk]:
    text = normalize_text(text)
    if not text:
        return []

    if chunk_overlap_chars >= chunk_chars:
        raise ValueError("chunk_overlap_chars must be < chunk_chars")

    chunks: list[Chunk] = []
    start = 0
    n = len(text)
    idx = 0

    while start < n:
        end = min(start + chunk_chars, n)
        chunk_text_ = text[start:end]
        chunk_id = _stable_id(doc_id, source_path, page_hint or "", str(start), chunk_text_)
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                source_path=source_path,
                page_hint=page_hint,
                text=chunk_text_,
                chunk_index=idx,
            )
        )
        idx += 1

        if end == n:
            break
        start = max(0, end - chunk_overlap_chars)

    return chunks


def ingest_paths(
    paths: list[Path],
    *,
    chunk_chars: int,
    chunk_overlap_chars: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in paths:
        p = p.expanduser().resolve()
        doc_id = _stable_id(str(p), str(p.stat().st_mtime_ns))
        texts = load_text_from_file(p)
        for (txt, page_hint) in texts:
            chunks.extend(
                chunk_text(
                    doc_id=doc_id,
                    source_path=str(p),
                    page_hint=page_hint,
                    text=txt,
                    chunk_chars=chunk_chars,
                    chunk_overlap_chars=chunk_overlap_chars,
                )
            )
    # Filter out chunks with no real text content (avoids BM25 division-by-zero)
    chunks = [c for c in chunks if c.text.strip()]
    return chunks
