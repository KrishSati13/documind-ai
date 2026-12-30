"""Shared data models and domain-specific exceptions for DocuMind AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DocuMindError(Exception):
    """Base exception for all user-facing DocuMind AI errors."""


class UnsupportedFileTypeError(DocuMindError):
    """Raised when an uploaded file has an extension outside the supported set."""


class EmptyDocumentError(DocuMindError):
    """Raised when a file is empty or yields no extractable text."""


class PasswordProtectedError(DocuMindError):
    """Raised when a PDF is encrypted and requires a password."""


class CorruptedDocumentError(DocuMindError):
    """Raised when a file cannot be parsed due to corruption or malformed content."""


class DuplicateDocumentError(DocuMindError):
    """Raised when a document with the same SHA-256 content hash already exists."""


class ConfigurationError(DocuMindError):
    """Raised when required configuration (such as an API key) is missing or invalid."""


class LLMProviderError(DocuMindError):
    """Raised when the configured LLM provider fails to generate a response."""


# ---------------------------------------------------------------------------
# Document & Chunk Models
# ---------------------------------------------------------------------------


@dataclass
class DocumentSegment:
    """A logical slice of a parsed document (page, slide, sheet, or section)."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """Output of a format-specific loader before chunking."""

    file_name: str
    file_type: str
    file_hash: str
    segments: list[DocumentSegment]
    page_count: int = 0
    ocr_pages: int = 0
    language: str = "en"
    warnings: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Return concatenated text across all segments."""
        return "\n\n".join(seg.text for seg in self.segments if seg.text.strip())

    @property
    def char_count(self) -> int:
        """Return total character count across all non-empty segments."""
        return sum(len(seg.text) for seg in self.segments)


@dataclass
class DocumentChunk:
    """A single chunk ready for embedding and indexing in ChromaDB."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentRecord:
    """Persistent registry entry describing an indexed document."""

    doc_id: str
    collection_name: str
    file_name: str
    file_type: str
    file_hash: str
    chunk_count: int
    page_count: int
    ocr_pages: int
    language: str
    char_count: int
    ingested_at: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-safe dictionary."""
        return {
            "doc_id": self.doc_id,
            "collection_name": self.collection_name,
            "file_name": self.file_name,
            "file_type": self.file_type,
            "file_hash": self.file_hash,
            "chunk_count": self.chunk_count,
            "page_count": self.page_count,
            "ocr_pages": self.ocr_pages,
            "language": self.language,
            "char_count": self.char_count,
            "ingested_at": self.ingested_at,
            "warnings": self.warnings,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentRecord:
        """Deserialize record from a dictionary."""
        return cls(
            doc_id=data["doc_id"],
            collection_name=data["collection_name"],
            file_name=data["file_name"],
            file_type=data["file_type"],
            file_hash=data["file_hash"],
            chunk_count=int(data.get("chunk_count", 0)),
            page_count=int(data.get("page_count", 0)),
            ocr_pages=int(data.get("ocr_pages", 0)),
            language=data.get("language", "unknown"),
            char_count=int(data.get("char_count", 0)),
            ingested_at=data.get("ingested_at", ""),
            warnings=list(data.get("warnings", [])),
        )


# ---------------------------------------------------------------------------
# Retrieval & RAG Response Models
# ---------------------------------------------------------------------------


@dataclass
class RetrievedChunk:
    """A chunk returned by the retriever along with relevance scores."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None

    @property
    def display_score(self) -> float:
        """Return the primary score used for display sorting."""
        if self.rerank_score is not None:
            return self.rerank_score
        return self.vector_score


@dataclass
class Citation:
    """Human-readable source reference attached to an answer."""

    source_index: int
    doc_id: str
    file_name: str
    location: str
    snippet: str
    score: float
    rrf_score: float | None = None
    rerank_score: float | None = None
    ocr_used: bool = False


@dataclass
class RAGResponse:
    """Complete result returned by the RAG pipeline for a single user query."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    mode: str = "qa"  # "qa", "summary", or "refusal"
    rewritten_query: str | None = None
    grounded: bool = True
    refused: bool = False
    max_vector_score: float = 0.0
    retrieved_count: int = 0
    debug_info: dict[str, Any] = field(default_factory=dict)
