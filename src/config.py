"""Centralized configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env once on module import; existing environment variables still take precedence.
load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".pptx",
    ".txt",
    ".md",
    ".csv",
    ".xlsx",
    ".html",
    ".htm",
    ".png",
    ".jpg",
    ".jpeg",
)


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable safely."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    """Parse an integer environment variable safely."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Parse a float environment variable safely."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass
class AppConfig:
    """Runtime configuration for ingestion, retrieval, generation, and storage."""

    # Storage paths
    chroma_persist_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "data" / "chroma_db"))
        )
    )
    registry_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("REGISTRY_PATH", str(PROJECT_ROOT / "data" / "documents_registry.json"))
        )
    )

    # Chunking
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )

    # Retrieval
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))
    score_threshold: float = field(default_factory=lambda: _env_float("SCORE_THRESHOLD", 0.35))
    use_hybrid_search: bool = field(default_factory=lambda: _env_bool("USE_HYBRID_SEARCH", True))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    use_reranker: bool = field(default_factory=lambda: _env_bool("USE_RERANKER", False))
    reranker_model: str = field(
        default_factory=lambda: os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )
    candidate_multiplier: int = field(
        default_factory=lambda: _env_int("CANDIDATE_MULTIPLIER", 3)
    )

    # LLM settings
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    )
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2").strip()
    )
    # Kept strictly low (0.0 to 0.2) to reduce hallucination on grounded QA.
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.1))
    max_tokens: int = field(default_factory=lambda: _env_int("MAX_TOKENS", 1024))

    # Ingestion & OCR
    ocr_min_chars_per_page: int = field(
        default_factory=lambda: _env_int("OCR_MIN_CHARS_PER_PAGE", 40)
    )
    ocr_dpi: int = field(default_factory=lambda: _env_int("OCR_DPI", 200))
    ocr_language: str = field(default_factory=lambda: os.getenv("OCR_LANGUAGE", "eng").strip())
    max_file_size_mb: int = field(default_factory=lambda: _env_int("MAX_FILE_SIZE_MB", 100))
    upsert_batch_size: int = field(default_factory=lambda: _env_int("UPSERT_BATCH_SIZE", 100))

    # Summarization
    summary_batch_chars: int = field(
        default_factory=lambda: _env_int("SUMMARY_BATCH_CHARS", 6000)
    )

    def validate(self) -> None:
        """Validate core config invariants so bad parameters fail early."""
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not 0.0 <= self.temperature <= 0.2:
            raise ValueError("temperature must be between 0.0 and 0.2 for strict grounding")
        if not -1.0 <= self.score_threshold <= 1.0:
            raise ValueError("score_threshold must be between -1.0 and 1.0")
        if self.llm_provider not in {"gemini", "openai", "ollama"}:
            raise ValueError(f"Unsupported llm_provider: {self.llm_provider!r}")

    def active_model_name(self) -> str:
        """Return the model name corresponding to the active LLM provider."""
        if self.llm_provider == "gemini":
            return self.gemini_model
        if self.llm_provider == "openai":
            return self.openai_model
        return self.ollama_model
