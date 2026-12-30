"""Swappable embedding provider interface with local sentence-transformers default."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Sequence

from src.config import AppConfig

logger = logging.getLogger("documind.embeddings")


class EmbeddingProvider(ABC):
    """Abstract interface so embedding models can be swapped without touching callers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return identifier of the underlying embedding model."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return vector dimensionality produced by this provider."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document chunks into float vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single user search query into a float vector."""


class SentenceTransformerEmbeddings(EmbeddingProvider):
    """Local HuggingFace sentence-transformers embedding provider.

    Runs entirely offline after the first model download, avoiding per-token
    API cost and keeping sensitive documents on the user's machine.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32) -> None:
        self._model_name = model_name
        self.batch_size = batch_size
        self._model = None  # Lazy-loaded so unit tests and imports stay fast.
        self._dim: int | None = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model '%s'...", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            dim_fn = getattr(
                self._model,
                "get_embedding_dimension",
                self._model.get_sentence_embedding_dimension,
            )
            self._dim = int(dim_fn())

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        assert self._dim is not None
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        # Normalizing vectors to unit length makes cosine similarity equal to dot product.
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        self._ensure_loaded()
        # BGE models benefit from a retrieval instruction prefix on queries.
        text = query
        if "bge-" in self._model_name.lower() and not query.lower().startswith("represent"):
            text = f"Represent this sentence for searching relevant passages: {query}"
        vector = self._model.encode(
            [text],
            show_progress_bar=False,
            normalize_embeddings=True,
        )[0]
        return vector.tolist()


def create_embedding_provider(config: AppConfig) -> EmbeddingProvider:
    """Create the configured embedding provider."""
    return SentenceTransformerEmbeddings(model_name=config.embedding_model)
