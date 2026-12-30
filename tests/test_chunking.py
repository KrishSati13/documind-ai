"""Unit tests for RecursiveTextChunker."""

from __future__ import annotations

import pytest

from src.chunking import RecursiveTextChunker
from src.models import DocumentSegment, ParsedDocument


def test_invalid_chunk_parameters() -> None:
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=100, chunk_overlap=-5)


def test_short_text_single_chunk() -> None:
    chunker = RecursiveTextChunker(chunk_size=800, chunk_overlap=150)
    chunks = chunker.split_text("Short paragraph with clear meaning.")
    assert chunks == ["Short paragraph with clear meaning."]


def test_empty_text_returns_no_chunks() -> None:
    chunker = RecursiveTextChunker(chunk_size=200, chunk_overlap=40)
    assert chunker.split_text("   \n\n  ") == []


def test_recursive_splitting_respects_size_and_overlap() -> None:
    paragraphs = [f"Paragraph {i}: " + ("policy guidance text " * 8) for i in range(6)]
    full_text = "\n\n".join(paragraphs)
    chunker = RecursiveTextChunker(chunk_size=300, chunk_overlap=60)
    chunks = chunker.split_text(full_text)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 300
    # Adjacent chunks should share overlapping content.
    overlap_found = False
    for a, b in zip(chunks, chunks[1:]):
        tail_words = set(a.split()[-6:])
        head_words = set(b.split()[:12])
        if tail_words & head_words:
            overlap_found = True
    assert overlap_found


def test_chunk_document_preserves_metadata() -> None:
    parsed = ParsedDocument(
        file_name="demo.pdf",
        file_type="pdf",
        file_hash="abcdef1234567890",
        segments=[
            DocumentSegment(
                text="Sentence one. " * 40,
                metadata={"page_number": 2, "section": "Benefits", "ocr_used": True},
            )
        ],
        page_count=2,
        language="en",
    )
    chunker = RecursiveTextChunker(chunk_size=200, chunk_overlap=40)
    chunks = chunker.chunk_document(parsed, doc_id="abcdef123456")

    assert len(chunks) > 1
    for idx, ch in enumerate(chunks):
        assert ch.metadata["doc_id"] == "abcdef123456"
        assert ch.metadata["file_name"] == "demo.pdf"
        assert ch.metadata["page_number"] == 2
        assert ch.metadata["section"] == "Benefits"
        assert ch.metadata["ocr_used"] is True
        assert ch.metadata["chunk_index"] == idx
        assert ch.metadata["total_chunks"] == len(chunks)
