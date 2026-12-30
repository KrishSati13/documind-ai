"""Unit tests for HybridRetriever, RRF fusion, threshold gating, and reranker."""

from __future__ import annotations

from pathlib import Path

from src.chunking import RecursiveTextChunker
from src.config import AppConfig
from src.models import DocumentSegment, DuplicateDocumentError, ParsedDocument, RetrievedChunk
from src.retriever import BaseReranker, HybridRetriever, reciprocal_rank_fusion
from src.vectorstore import ChromaVectorStore
from tests.conftest import FakeEmbeddingProvider


class ReverseOrderReranker(BaseReranker):
    """Test reranker that boosts chunks containing a target keyword."""

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        for c in chunks:
            c.rerank_score = 10.0 if "ERR-404-SPECIAL" in c.text else 1.0
        return sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)[:top_k]


def _make_store(tmp_path: Path) -> tuple[AppConfig, ChromaVectorStore]:
    cfg = AppConfig(
        chroma_persist_dir=tmp_path / "chroma",
        registry_path=tmp_path / "registry.json",
        top_k=3,
        score_threshold=0.25,
        use_hybrid_search=True,
    )
    store = ChromaVectorStore(cfg, FakeEmbeddingProvider())
    return cfg, store


def _ingest_text(store: ChromaVectorStore, name: str, text: str, file_hash: str) -> str:
    parsed = ParsedDocument(
        file_name=name,
        file_type="txt",
        file_hash=file_hash,
        segments=[DocumentSegment(text=text, metadata={"file_name": name, "file_type": "txt"})],
    )
    doc_id = file_hash[:12]
    chunks = RecursiveTextChunker(chunk_size=300, chunk_overlap=30).chunk_document(parsed, doc_id)
    store.add_document(parsed, chunks)
    return doc_id


def test_duplicate_hash_rejected(tmp_path: Path) -> None:
    _, store = _make_store(tmp_path)
    _ingest_text(store, "a.txt", "vacation policy 22 days", "1" * 64)
    try:
        _ingest_text(store, "a_copy.txt", "vacation policy 22 days", "1" * 64)
        assert False, "Expected DuplicateDocumentError"
    except DuplicateDocumentError:
        pass


def test_rrf_combines_ranks() -> None:
    c1 = RetrievedChunk(chunk_id="c1", text="alpha", metadata={}, vector_score=0.9)
    c2 = RetrievedChunk(chunk_id="c2", text="beta", metadata={}, vector_score=0.7)
    c3 = RetrievedChunk(chunk_id="c3", text="gamma", metadata={}, bm25_score=8.0)

    fused = reciprocal_rank_fusion([[c1, c2], [c2, c3]], rrf_k=60)
    # c2 appears in both lists, so it must outrank single-list c1 and c3.
    assert fused[0].chunk_id == "c2"
    assert fused[0].rrf_score > fused[1].rrf_score


def test_threshold_blocks_irrelevant_query_even_with_hybrid(tmp_path: Path) -> None:
    cfg, store = _make_store(tmp_path)
    _ingest_text(store, "hr.txt", "Employees receive 22 vacation days per year.", "a" * 64)
    retriever = HybridRetriever(store, cfg)

    hits, max_sim = retriever.retrieve("quantum superconductor recipe", score_threshold=0.5)
    assert hits == []
    assert max_sim < 0.5


def test_scope_single_doc_vs_all_docs(tmp_path: Path) -> None:
    cfg, store = _make_store(tmp_path)
    doc1 = _ingest_text(store, "alpha.txt", "Project Alpha budget is five million dollars.", "b" * 64)
    doc2 = _ingest_text(store, "beta.txt", "Project Beta timeline is twelve months.", "c" * 64)
    retriever = HybridRetriever(store, cfg)

    only_doc1, _ = retriever.retrieve("Project Alpha budget", doc_ids=[doc1], score_threshold=0.1)
    assert only_doc1
    assert all(h.metadata["doc_id"] == doc1 for h in only_doc1)

    only_doc2, _ = retriever.retrieve("Project Beta timeline", doc_ids=[doc2], score_threshold=0.1)
    assert only_doc2
    assert all(h.metadata["doc_id"] == doc2 for h in only_doc2)


def test_reranker_reorders_candidates(tmp_path: Path) -> None:
    cfg, store = _make_store(tmp_path)
    _ingest_text(store, "doc1.txt", "General error troubleshooting guide for servers.", "d" * 64)
    _ingest_text(store, "doc2.txt", "Reference ERR-404-SPECIAL troubleshooting guide for servers.", "e" * 64)

    retriever = HybridRetriever(store, cfg, reranker=ReverseOrderReranker())
    hits, _ = retriever.retrieve(
        "troubleshooting guide for servers",
        score_threshold=0.1,
        use_reranker=True,
    )
    assert hits
    assert "ERR-404-SPECIAL" in hits[0].text
    assert hits[0].rerank_score == 10.0
