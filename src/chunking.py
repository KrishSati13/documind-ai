"""Recursive character text splitter that preserves segment metadata."""

from __future__ import annotations

from typing import Sequence

from src.models import DocumentChunk, ParsedDocument

DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "! ",
    "? ",
    "; ",
    ", ",
    " ",
    "",
)


class RecursiveTextChunker:
    """Split text recursively from coarse boundaries (paragraphs) down to chars.

    Why recursive splitting instead of fixed-size slicing?
    Fixed slicing cuts mid-word or mid-sentence, damaging semantic coherence and
    lowering embedding quality. Recursive splitting tries paragraphs first, then
    newlines, then sentences, falling back to characters only when necessary.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators)

    def split_text(self, text: str) -> list[str]:
        """Split a single string into overlapping chunks <= chunk_size characters."""
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        atoms = self._recursive_split(text, list(self.separators))
        return self._merge_with_overlap(atoms)

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Break text using the first separator that splits it into smaller pieces."""
        if len(text) <= self.chunk_size or not separators:
            return [text]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            # Final fallback: hard character window when no whitespace exists.
            step = self.chunk_size
            return [text[i : i + step] for i in range(0, len(text), step)]

        if sep not in text:
            return self._recursive_split(text, remaining_seps)

        raw_parts = text.split(sep)
        pieces: list[str] = []
        for idx, part in enumerate(raw_parts):
            # Re-attach separator suffix so sentences/paragraphs keep natural punctuation.
            candidate = part if idx == len(raw_parts) - 1 else f"{part}{sep}"
            if not candidate.strip():
                continue
            if len(candidate) <= self.chunk_size:
                pieces.append(candidate)
            else:
                pieces.extend(self._recursive_split(candidate, remaining_seps))
        return pieces

    def _merge_with_overlap(self, atoms: list[str]) -> list[str]:
        """Pack small atomic pieces up to chunk_size, keeping trailing overlap."""
        chunks: list[str] = []
        current = ""

        for atom in atoms:
            if not current:
                current = atom
                continue
            if len(current) + len(atom) <= self.chunk_size:
                current += atom
                continue

            flushed = current.strip()
            if flushed:
                chunks.append(flushed)

            # Carry the tail of the previous chunk forward so facts spanning a
            # boundary remain retrievable from either adjacent chunk.
            overlap_tail = flushed[-self.chunk_overlap :] if self.chunk_overlap > 0 else ""
            # Trim partial leading word inside the overlap window for cleaner context.
            if overlap_tail and " " in overlap_tail and len(flushed) > self.chunk_overlap:
                overlap_tail = overlap_tail.split(" ", 1)[1]

            if overlap_tail and len(overlap_tail) + len(atom) <= self.chunk_size:
                current = f"{overlap_tail} {atom.lstrip()}" if not overlap_tail.endswith((" ", "\n")) else f"{overlap_tail}{atom}"
            else:
                current = atom

        if current.strip():
            chunks.append(current.strip())

        return chunks

    def chunk_document(self, parsed_doc: ParsedDocument, doc_id: str) -> list[DocumentChunk]:
        """Chunk every segment of a ParsedDocument while copying all source metadata."""
        all_chunks: list[DocumentChunk] = []
        chunk_idx = 0

        for segment in parsed_doc.segments:
            texts = self.split_text(segment.text)
            for piece in texts:
                metadata = dict(segment.metadata)
                metadata["doc_id"] = doc_id
                metadata["file_name"] = parsed_doc.file_name
                metadata["file_type"] = parsed_doc.file_type
                metadata["file_hash"] = parsed_doc.file_hash
                metadata["language"] = parsed_doc.language
                metadata["chunk_index"] = chunk_idx
                metadata["char_count"] = len(piece)

                chunk_id = f"{doc_id}_c{chunk_idx:05d}"
                all_chunks.append(
                    DocumentChunk(chunk_id=chunk_id, text=piece, metadata=metadata)
                )
                chunk_idx += 1

        total = len(all_chunks)
        for chunk in all_chunks:
            chunk.metadata["total_chunks"] = total
        return all_chunks
