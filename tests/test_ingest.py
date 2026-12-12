from __future__ import annotations

import pytest

from ragassist.ingest import chunk_text, normalize_text


def test_normalize_text_strips_pdf_icon_artifacts() -> None:
    raw = "/envelopejane.doe@example.com  \r\n  /phone+1 555-0100\u00a0\uf0b7"
    cleaned = normalize_text(raw)
    assert "jane.doe@example.com" in cleaned
    assert "+1 555-0100" in cleaned
    assert "/envelope" not in cleaned
    assert "/phone" not in cleaned
    assert "\uf0b7" not in cleaned


def test_chunk_text_respects_overlap_and_bounds() -> None:
    text = "A" * 100 + "\n" + "B" * 100
    chunks = chunk_text(
        doc_id="doc1",
        source_path="sample.txt",
        page_hint="page 1",
        text=text,
        chunk_chars=120,
        chunk_overlap_chars=20,
    )
    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
    assert chunks[0].page_hint == "page 1"
    assert len(chunks[0].text) == 120


def test_chunk_text_empty_returns_empty() -> None:
    assert (
        chunk_text(
            doc_id="d",
            source_path="empty.txt",
            page_hint=None,
            text="   \n\t  ",
            chunk_chars=100,
            chunk_overlap_chars=10,
        )
        == []
    )


def test_chunk_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap_chars"):
        chunk_text(
            doc_id="d",
            source_path="a.txt",
            page_hint=None,
            text="hello world",
            chunk_chars=50,
            chunk_overlap_chars=50,
        )
