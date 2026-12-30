"""End-to-end orchestration for DocuMind AI ingestion, Q&A, memory, and summarization."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from src.chunking import RecursiveTextChunker
from src.config import AppConfig
from src.embeddings import EmbeddingProvider, create_embedding_provider
from src.llm import LLMProvider, create_llm_provider
from src.loaders import load_document
from src.models import (
    Citation,
    DocumentChunk,
    DocumentRecord,
    RAGResponse,
    RetrievedChunk,
)
from src.prompts import (
    NOT_AVAILABLE_MESSAGE,
    QA_SYSTEM_PROMPT,
    QA_USER_TEMPLATE,
    QUERY_REWRITE_SYSTEM_PROMPT,
    QUERY_REWRITE_USER_TEMPLATE,
)
from src.retriever import HybridRetriever
from src.summarizer import MapReduceSummarizer, is_summary_query
from src.utils import format_context_block, format_location, make_snippet
from src.vectorstore import ChromaVectorStore

logger = logging.getLogger("documind.pipeline")

ProgressCallback = Callable[[float, str], None]


def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """Convert retrieved chunks into user-facing source citations."""
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        citations.append(
            Citation(
                source_index=idx,
                doc_id=str(chunk.metadata.get("doc_id", "")),
                file_name=str(chunk.metadata.get("file_name", "unknown")),
                location=format_location(chunk.metadata),
                snippet=make_snippet(chunk.text, max_chars=240),
                score=round(chunk.vector_score, 4),
                rrf_score=round(chunk.rrf_score, 4) if chunk.rrf_score else None,
                rerank_score=round(chunk.rerank_score, 4) if chunk.rerank_score is not None else None,
                ocr_used=bool(chunk.metadata.get("ocr_used", False)),
            )
        )
    return citations


def _build_summary_citations(chunks: list[DocumentChunk], max_citations: int = 8) -> list[Citation]:
    """Pick representative source references across the document for a summary."""
    seen_locations: set[tuple[str, str]] = set()
    citations: list[Citation] = []
    for chunk in chunks:
        fname = str(chunk.metadata.get("file_name", "unknown"))
        loc = format_location(chunk.metadata)
        key = (fname, loc)
        if key in seen_locations:
            continue
        seen_locations.add(key)
        citations.append(
            Citation(
                source_index=len(citations) + 1,
                doc_id=str(chunk.metadata.get("doc_id", "")),
                file_name=fname,
                location=loc,
                snippet=make_snippet(chunk.text, max_chars=180),
                score=1.0,
                ocr_used=bool(chunk.metadata.get("ocr_used", False)),
            )
        )
        if len(citations) >= max_citations:
            break
    return citations


def _format_chat_history(chat_history: list[dict[str, str]], max_turns: int = 6) -> str:
    """Format the most recent chat turns for follow-up query rewriting."""
    recent = chat_history[-max_turns:]
    lines = []
    for msg in recent:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content[:500]}")
    return "\n".join(lines)


class RAGPipeline:
    """High-level facade tying together loading, chunking, indexing, retrieval, and QA."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        embeddings: EmbeddingProvider | None = None,
        vectorstore: ChromaVectorStore | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.config.validate()

        self.embeddings = embeddings or create_embedding_provider(self.config)
        self.vectorstore = vectorstore or ChromaVectorStore(self.config, self.embeddings)
        self.retriever = HybridRetriever(self.vectorstore, self.config)
        self.chunker = RecursiveTextChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        # LLM can be injected (useful for tests) or lazily initialized when needed.
        self._llm = llm

    def set_llm(self, llm: LLMProvider | None) -> None:
        """Replace or reset the active LLM provider (e.g. when sidebar settings change)."""
        self._llm = llm

    def get_llm(self) -> LLMProvider:
        """Return the active LLM provider, creating it from config on first use."""
        if self._llm is None:
            self._llm = create_llm_provider(self.config)
        return self._llm

    def update_chunking(self, chunk_size: int, chunk_overlap: int) -> None:
        """Update chunking configuration for subsequent ingestions."""
        self.config.chunk_size = chunk_size
        self.config.chunk_overlap = chunk_overlap
        self.config.validate()
        self.chunker = RecursiveTextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    def ingest_file(
        self,
        file_path: Path | str,
        progress_cb: ProgressCallback | None = None,
    ) -> DocumentRecord:
        """Parse, chunk, embed, and persist a document into ChromaDB."""
        path = Path(file_path)

        def parse_cb(frac: float, msg: str) -> None:
            if progress_cb:
                progress_cb(0.05 + 0.50 * frac, msg)

        parsed = load_document(path, self.config, progress_cb=parse_cb)
        doc_id = parsed.file_hash[:12]

        if progress_cb:
            progress_cb(0.58, f"Chunking '{parsed.file_name}'...")
        chunks = self.chunker.chunk_document(parsed, doc_id=doc_id)

        def index_cb(frac: float, msg: str) -> None:
            if progress_cb:
                progress_cb(0.62 + 0.36 * frac, msg)

        record = self.vectorstore.add_document(parsed, chunks, progress_cb=index_cb)
        self.retriever.invalidate_cache()

        if progress_cb:
            progress_cb(1.0, f"Indexed '{record.file_name}' ({record.chunk_count} chunks)")
        return record

    def list_documents(self) -> list[DocumentRecord]:
        """Return all currently indexed documents."""
        return self.vectorstore.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        """Delete an indexed document and clear the BM25 cache."""
        deleted = self.vectorstore.delete_document(doc_id)
        if deleted:
            self.retriever.invalidate_cache()
        return deleted

    # ------------------------------------------------------------------
    # Question answering
    # ------------------------------------------------------------------

    def rewrite_query(self, question: str, chat_history: list[dict[str, str]]) -> str:
        """Rewrite a follow-up question into a standalone search query using history."""
        formatted_history = _format_chat_history(chat_history)
        if not formatted_history:
            return question
        try:
            rewritten = self.get_llm().generate(
                QUERY_REWRITE_SYSTEM_PROMPT,
                QUERY_REWRITE_USER_TEMPLATE.format(
                    history=formatted_history,
                    question=question,
                ),
                temperature=0.0,
                max_tokens=120,
            )
            cleaned = rewritten.strip().strip('"').splitlines()[0].strip()
            return cleaned or question
        except Exception as exc:
            logger.warning("Query rewrite failed (%s); using original query.", exc)
            return question

    def answer(
        self,
        question: str,
        *,
        doc_ids: list[str] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
        use_hybrid: bool | None = None,
        use_reranker: bool | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> RAGResponse:
        """Answer a user question strictly from indexed documents."""
        clean_q = question.strip()
        if not clean_q:
            return RAGResponse(
                answer="Please enter a question about your uploaded documents.",
                mode="refusal",
                grounded=True,
                refused=True,
            )

        if not self.list_documents():
            return RAGResponse(
                answer=NOT_AVAILABLE_MESSAGE,
                mode="refusal",
                grounded=True,
                refused=True,
                debug_info={"reason": "no_documents_indexed"},
            )

        # Path 1: Summarization intent -> Map-Reduce over ALL chunks of target doc(s).
        if is_summary_query(clean_q):
            all_chunks = self.vectorstore.get_all_chunks(doc_ids)
            if not all_chunks:
                return RAGResponse(
                    answer=NOT_AVAILABLE_MESSAGE,
                    mode="refusal",
                    grounded=True,
                    refused=True,
                    debug_info={"reason": "target_doc_empty"},
                )
            summarizer = MapReduceSummarizer(
                self.get_llm(),
                batch_chars=self.config.summary_batch_chars,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            summary_text, stats = summarizer.summarize(all_chunks, progress_cb=progress_cb)
            return RAGResponse(
                answer=summary_text or NOT_AVAILABLE_MESSAGE,
                citations=_build_summary_citations(all_chunks),
                mode="summary",
                grounded=True,
                refused=not bool(summary_text),
                max_vector_score=1.0,
                retrieved_count=len(all_chunks),
                debug_info=stats,
            )

        # Path 2: Standard Q&A -> optional follow-up query rewriting.
        effective_query = clean_q
        rewritten: str | None = None
        if chat_history:
            candidate = self.rewrite_query(clean_q, chat_history)
            if candidate.lower() != clean_q.lower():
                effective_query = candidate
                rewritten = candidate

        # Retrieve relevant chunks with hybrid RRF + similarity threshold gating.
        chunks, max_score = self.retriever.retrieve(
            effective_query,
            top_k=top_k,
            score_threshold=score_threshold,
            doc_ids=doc_ids,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )

        # Short-circuit refusal BEFORE calling the LLM: zero cost, zero hallucination risk.
        if not chunks:
            return RAGResponse(
                answer=NOT_AVAILABLE_MESSAGE,
                citations=[],
                mode="refusal",
                rewritten_query=rewritten,
                grounded=True,
                refused=True,
                max_vector_score=round(max_score, 4),
                retrieved_count=0,
                debug_info={"reason": "below_similarity_threshold"},
            )

        context_block = format_context_block(chunks)
        user_prompt = QA_USER_TEMPLATE.format(
            context=context_block,
            question=effective_query,
            not_available=NOT_AVAILABLE_MESSAGE,
        )

        raw_answer = self.get_llm().generate(
            QA_SYSTEM_PROMPT,
            user_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        ).strip()

        if not raw_answer or raw_answer == NOT_AVAILABLE_MESSAGE or (
            NOT_AVAILABLE_MESSAGE.lower() in raw_answer.lower()
            and len(raw_answer) <= len(NOT_AVAILABLE_MESSAGE) + 15
        ):
            return RAGResponse(
                answer=NOT_AVAILABLE_MESSAGE,
                citations=[],
                mode="refusal",
                rewritten_query=rewritten,
                grounded=True,
                refused=True,
                max_vector_score=round(max_score, 4),
                retrieved_count=len(chunks),
                debug_info={"reason": "llm_refusal"},
            )

        return RAGResponse(
            answer=raw_answer,
            citations=_build_citations(chunks),
            mode="qa",
            rewritten_query=rewritten,
            grounded=True,
            refused=False,
            max_vector_score=round(max_score, 4),
            retrieved_count=len(chunks),
            debug_info={
                "effective_query": effective_query,
                "hybrid": self.config.use_hybrid_search if use_hybrid is None else use_hybrid,
                "reranker": self.config.use_reranker if use_reranker is None else use_reranker,
            },
        )
