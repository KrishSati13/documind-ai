"""Persistent ChromaDB vector store with one collection per document."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import chromadb

from src.config import AppConfig
from src.embeddings import EmbeddingProvider
from src.models import (
    DocumentChunk,
    DocumentRecord,
    DuplicateDocumentError,
    ParsedDocument,
    RetrievedChunk,
)
from src.utils import make_collection_name

logger = logging.getLogger("documind.vectorstore")

ProgressCallback = Callable[[float, str], None]


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """ChromaDB only accepts str, int, float, or bool metadata values."""
    clean: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


class ChromaVectorStore:
    """Manage per-document ChromaDB collections and a persistent JSON registry.

    Why one collection per document?
    Deleting a document is an O(1) collection drop, single-document queries never
    waste HNSW hops scanning unrelated files, and duplicate uploads are caught
    instantly via the SHA-256 hash stored in the registry.
    """

    def __init__(self, config: AppConfig, embeddings: EmbeddingProvider) -> None:
        self.config = config
        self.embeddings = embeddings
        self.persist_dir = Path(config.chroma_persist_dir)
        self.registry_path = Path(config.registry_path)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._registry: dict[str, DocumentRecord] = self._load_registry()

    # ------------------------------------------------------------------
    # Registry persistence
    # ------------------------------------------------------------------

    def _load_registry(self) -> dict[str, DocumentRecord]:
        if not self.registry_path.exists():
            return {}
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return {
                doc_id: DocumentRecord.from_dict(entry)
                for doc_id, entry in raw.items()
            }
        except Exception as exc:
            logger.warning("Failed to load registry %s: %s. Starting fresh.", self.registry_path, exc)
            return {}

    def _save_registry(self) -> None:
        payload = {doc_id: rec.to_dict() for doc_id, rec in self._registry.items()}
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Document lifecycle
    # ------------------------------------------------------------------

    def has_hash(self, file_hash: str) -> bool:
        """Return True if a document with the exact SHA-256 hash is already indexed."""
        return any(rec.file_hash == file_hash for rec in self._registry.values())

    def get_record_by_hash(self, file_hash: str) -> DocumentRecord | None:
        """Look up an existing document record by SHA-256 hash."""
        for rec in self._registry.values():
            if rec.file_hash == file_hash:
                return rec
        return None

    def list_documents(self) -> list[DocumentRecord]:
        """Return all indexed documents sorted newest-first."""
        return sorted(
            self._registry.values(),
            key=lambda r: r.ingested_at,
            reverse=True,
        )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        """Return metadata for a single indexed document."""
        return self._registry.get(doc_id)

    def add_document(
        self,
        parsed_doc: ParsedDocument,
        chunks: list[DocumentChunk],
        progress_cb: ProgressCallback | None = None,
    ) -> DocumentRecord:
        """Embed chunks in batches and persist them in a dedicated Chroma collection."""
        existing = self.get_record_by_hash(parsed_doc.file_hash)
        if existing is not None:
            raise DuplicateDocumentError(
                f"'{parsed_doc.file_name}' is a duplicate of already-indexed "
                f"'{existing.file_name}' (matching SHA-256 hash)."
            )

        doc_id = parsed_doc.file_hash[:12]
        collection_name = make_collection_name(parsed_doc.file_hash)

        # Configure HNSW with cosine distance so 1 - distance == cosine similarity.
        collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "file_name": parsed_doc.file_name,
                "doc_id": doc_id,
            },
        )

        batch_size = max(1, self.config.upsert_batch_size)
        total = len(chunks)
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            ids = [c.chunk_id for c in batch]
            texts = [c.text for c in batch]
            metadatas = [_sanitize_metadata(c.metadata) for c in batch]
            vectors = self.embeddings.embed_documents(texts)

            collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=vectors,
            )
            if progress_cb:
                done = min(start + len(batch), total)
                progress_cb(
                    done / max(total, 1),
                    f"Indexed {done}/{total} chunks for {parsed_doc.file_name}",
                )

        record = DocumentRecord(
            doc_id=doc_id,
            collection_name=collection_name,
            file_name=parsed_doc.file_name,
            file_type=parsed_doc.file_type,
            file_hash=parsed_doc.file_hash,
            chunk_count=total,
            page_count=parsed_doc.page_count,
            ocr_pages=parsed_doc.ocr_pages,
            language=parsed_doc.language,
            char_count=parsed_doc.char_count,
            ingested_at=datetime.now(timezone.utc).isoformat(),
            warnings=list(parsed_doc.warnings),
        )
        self._registry[doc_id] = record
        self._save_registry()
        logger.info("Indexed '%s' (%d chunks) in collection '%s'", record.file_name, total, collection_name)
        return record

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document's Chroma collection and remove it from the registry."""
        record = self._registry.pop(doc_id, None)
        if record is None:
            return False
        try:
            self.client.delete_collection(name=record.collection_name)
        except Exception as exc:
            logger.warning("Collection '%s' delete warning: %s", record.collection_name, exc)
        self._save_registry()
        logger.info("Deleted document '%s' (%s)", record.file_name, doc_id)
        return True

    def get_all_chunks(self, doc_ids: list[str] | None = None) -> list[DocumentChunk]:
        """Fetch all stored chunks (ordered by chunk_index) for BM25 or summarization."""
        target_records = self._resolve_records(doc_ids)
        collected: list[DocumentChunk] = []

        for record in target_records:
            try:
                collection = self.client.get_collection(name=record.collection_name)
                result = collection.get(include=["documents", "metadatas"])
            except Exception as exc:
                logger.warning("Failed reading collection '%s': %s", record.collection_name, exc)
                continue

            ids = result.get("ids") or []
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            rows = [
                DocumentChunk(chunk_id=cid, text=text, metadata=dict(meta or {}))
                for cid, text, meta in zip(ids, docs, metas)
            ]
            rows.sort(key=lambda c: int(c.metadata.get("chunk_index", 0)))
            collected.extend(rows)

        return collected

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Query one or all document collections and return chunks sorted by cosine similarity."""
        target_records = self._resolve_records(doc_ids)
        if not target_records:
            return []

        query_vec = self.embeddings.embed_query(query)
        hits: list[RetrievedChunk] = []

        for record in target_records:
            if record.chunk_count == 0:
                continue
            try:
                collection = self.client.get_collection(name=record.collection_name)
                n_results = min(top_k, record.chunk_count)
                result = collection.query(
                    query_embeddings=[query_vec],
                    n_results=n_results,
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:
                logger.warning("Query failed on collection '%s': %s", record.collection_name, exc)
                continue

            ids = (result.get("ids") or [[]])[0]
            docs = (result.get("documents") or [[]])[0]
            metas = (result.get("metadatas") or [[]])[0]
            dists = (result.get("distances") or [[]])[0]

            for cid, text, meta, dist in zip(ids, docs, metas, dists):
                # Chroma cosine distance = 1 - cosine_similarity, range [0, 2].
                sim = max(-1.0, min(1.0, 1.0 - float(dist)))
                hits.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        text=text,
                        metadata=dict(meta or {}),
                        vector_score=sim,
                    )
                )

        hits.sort(key=lambda c: c.vector_score, reverse=True)
        return hits[:top_k]

    def _resolve_records(self, doc_ids: list[str] | None) -> list[DocumentRecord]:
        if doc_ids is None:
            return self.list_documents()
        return [self._registry[d] for d in doc_ids if d in self._registry]
