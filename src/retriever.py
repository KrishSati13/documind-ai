"""Hybrid retriever combining ChromaDB dense vectors, BM25, RRF, and optional reranking."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod

from rank_bm25 import BM25Okapi

from src.config import AppConfig
from src.models import DocumentChunk, RetrievedChunk
from src.vectorstore import ChromaVectorStore

logger = logging.getLogger("documind.retriever")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    """Simple alphanumeric tokenizer preserving IDs, codes, and numbers for BM25."""
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Formula: RRF(d) = sum over lists i of 1 / (rrf_k + rank_i(d))
    Why RRF? Cosine similarity and BM25 live on incompatible scales. RRF relies
    only on rank positions, so neither signal dominates unfairly.
    """
    merged: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for results in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (rrf_k + rank))
            if chunk.chunk_id not in merged:
                merged[chunk.chunk_id] = chunk
            else:
                existing = merged[chunk.chunk_id]
                # Preserve the best individual signals from either retrieval list.
                existing.vector_score = max(existing.vector_score, chunk.vector_score)
                existing.bm25_score = max(existing.bm25_score, chunk.bm25_score)

    fused = list(merged.values())
    for chunk in fused:
        chunk.rrf_score = scores[chunk.chunk_id]

    fused.sort(key=lambda c: (c.rrf_score, c.vector_score), reverse=True)
    return fused


class BaseReranker(ABC):
    """Abstract interface for optional cross-encoder reranking."""

    @abstractmethod
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Score (query, chunk) pairs jointly and return the top_k reordered chunks."""


class CrossEncoderReranker(BaseReranker):
    """Optional cross-encoder reranker from sentence-transformers."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder reranker '%s'...", self.model_name)
            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not chunks:
            return []
        self._ensure_loaded()
        pairs = [(query, c.text) for c in chunks]
        raw_scores = self._model.predict(pairs)
        for chunk, score in zip(chunks, raw_scores):
            chunk.rerank_score = float(score)
        ranked = sorted(chunks, key=lambda c: c.rerank_score or float("-inf"), reverse=True)
        return ranked[:top_k]


class HybridRetriever:
    """Coordinate dense search, BM25 keyword search, RRF fusion, threshold gating, and reranking."""

    def __init__(
        self,
        vectorstore: ChromaVectorStore,
        config: AppConfig,
        reranker: BaseReranker | None = None,
    ) -> None:
        self.vectorstore = vectorstore
        self.config = config
        self._reranker = reranker
        # Cached BM25 index keyed by tuple of sorted doc_ids and chunk signature.
        self._bm25_cache: dict[str, tuple[list[DocumentChunk], BM25Okapi]] = {}

    def invalidate_cache(self) -> None:
        """Clear cached BM25 indexes whenever documents are added or deleted."""
        self._bm25_cache.clear()

    def _get_bm25_index(
        self, doc_ids: list[str] | None
    ) -> tuple[list[DocumentChunk], BM25Okapi | None]:
        records = (
            self.vectorstore.list_documents()
            if doc_ids is None
            else [r for d in doc_ids if (r := self.vectorstore.get_document(d))]
        )
        if not records:
            return [], None

        cache_key = "|".join(sorted(f"{r.doc_id}:{r.chunk_count}" for r in records))
        if cache_key in self._bm25_cache:
            return self._bm25_cache[cache_key]

        chunks = self.vectorstore.get_all_chunks(doc_ids)
        if not chunks:
            return [], None

        tokenized_corpus = [tokenize(c.text) for c in chunks]
        index = BM25Okapi(tokenized_corpus)
        self._bm25_cache[cache_key] = (chunks, index)
        return chunks, index

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        doc_ids: list[str] | None,
    ) -> list[RetrievedChunk]:
        chunks, bm25 = self._get_bm25_index(doc_ids)
        if not chunks or bm25 is None:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        scores = bm25.get_scores(tokens)
        scored_pairs = [
            (chunk, float(score))
            for chunk, score in zip(chunks, scores)
            if float(score) > 0.0
        ]
        scored_pairs.sort(key=lambda item: item[1], reverse=True)

        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                metadata=dict(chunk.metadata),
                bm25_score=score,
            )
            for chunk, score in scored_pairs[:top_k]
        ]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        doc_ids: list[str] | None = None,
        use_hybrid: bool | None = None,
        use_reranker: bool | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        """Return (passing_chunks, max_vector_similarity).

        Crucial grounding design:
        Even when hybrid search (RRF) is enabled, we gate on the raw dense cosine
        similarity threshold so completely off-topic queries cannot slip through
        just because rank #1 always receives a positive RRF score of 1/(k+1).
        """
        k = top_k if top_k is not None else self.config.top_k
        threshold = score_threshold if score_threshold is not None else self.config.score_threshold
        hybrid = self.config.use_hybrid_search if use_hybrid is None else use_hybrid
        rerank = self.config.use_reranker if use_reranker is None else use_reranker

        fetch_k = max(k, k * self.config.candidate_multiplier) if (hybrid or rerank) else k
        vector_hits = self.vectorstore.similarity_search(query, top_k=fetch_k, doc_ids=doc_ids)

        if not vector_hits:
            return [], 0.0

        max_vec_score = max(c.vector_score for c in vector_hits)

        # Look up dense scores for any BM25-only hit so every candidate displays a real score.
        vector_score_map = {c.chunk_id: c.vector_score for c in vector_hits}

        if hybrid:
            bm25_hits = self._bm25_search(query, top_k=fetch_k, doc_ids=doc_ids)
            if bm25_hits:
                for hit in bm25_hits:
                    if hit.chunk_id in vector_score_map:
                        hit.vector_score = vector_score_map[hit.chunk_id]
                candidates = reciprocal_rank_fusion([vector_hits, bm25_hits], rrf_k=self.config.rrf_k)
            else:
                candidates = vector_hits
        else:
            candidates = vector_hits

        # Strict grounding gate: if even the closest semantic match falls below threshold,
        # treat the query as unanswerable from the uploaded documents.
        if max_vec_score < threshold:
            return [], max_vec_score

        # Keep chunks that either pass the semantic threshold or had a strong exact keyword match.
        filtered = [
            c
            for c in candidates
            if c.vector_score >= threshold or (hybrid and c.bm25_score > 0.0 and c.vector_score >= threshold - 0.12)
        ]
        if not filtered:
            return [], max_vec_score

        if rerank:
            reranker = self._reranker or CrossEncoderReranker(self.config.reranker_model)
            self._reranker = reranker
            try:
                filtered = reranker.rerank(query, filtered[:fetch_k], top_k=k)
            except Exception as exc:
                logger.warning("Reranker failed (%s); falling back to pre-rerank order.", exc)
                filtered = filtered[:k]
        else:
            filtered = filtered[:k]

        return filtered, max_vec_score
