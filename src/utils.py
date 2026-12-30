"""General helpers for hashing, text cleanup, metadata formatting, and logging."""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path

from src.models import RetrievedChunk


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging once and return the DocuMind logger."""
    root = logging.getLogger("documind")
    if not root.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(level)
    return root


def compute_file_hash(file_path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute a streaming SHA-256 hex digest so large files stay memory-safe."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as handle:
        while block := handle.read(chunk_size):
            sha256.update(block)
    return sha256.hexdigest()


def compute_bytes_hash(data: bytes) -> str:
    """Compute the SHA-256 hex digest of an in-memory byte buffer."""
    return hashlib.sha256(data).hexdigest()


def make_collection_name(file_hash: str) -> str:
    """Build a valid ChromaDB collection name from a document's SHA-256 hash.

    ChromaDB requires collection names of 3-63 chars using [a-zA-Z0-9._-],
    starting and ending with an alphanumeric character.
    """
    short_hash = re.sub(r"[^a-z0-9]", "", file_hash.lower())[:24]
    return f"dm_{short_hash}"


def clean_text(text: str) -> str:
    """Normalize Unicode and whitespace while keeping line breaks and table pipes."""
    if not text:
        return ""
    # NFC keeps accented and non-English glyphs in canonical composed form.
    normalized = unicodedata.normalize("NFC", text)
    # Remove null bytes and invisible control characters except tab/newline.
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)
    # Normalize CRLF/CR to LF.
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs on each line without destroying table formatting.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    # Collapse 3+ consecutive blank lines down to a single paragraph break.
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_table_as_text(rows: list[list[object]], max_cols: int = 25) -> str:
    """Convert a 2D table into a clean Markdown-style pipe table for LLM readability."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        if not row:
            continue
        cells = [
            re.sub(r"\s+", " ", str(cell).strip()) if cell is not None else ""
            for cell in list(row)[:max_cols]
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return ""

    # Pad shorter rows so every line has consistent columns.
    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]

    header = padded[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def detect_language_simple(text: str) -> str:
    """Detect whether text is primarily English/Latin or another script.

    This dependency-free heuristic avoids false negatives in offline/air-gapped
    setups while flagging non-Latin scripts and common European accented text.
    """
    sample = text[:3000].strip()
    if not sample:
        return "unknown"

    alpha_chars = [ch for ch in sample if ch.isalpha()]
    if not alpha_chars:
        return "unknown"

    script_counts: dict[str, int] = {
        "devanagari": 0,
        "cjk": 0,
        "arabic": 0,
        "cyrillic": 0,
        "latin": 0,
        "non_ascii_latin": 0,
    }
    for ch in alpha_chars:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            script_counts["devanagari"] += 1
        elif 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF or 0xAC00 <= code <= 0xD7AF:
            script_counts["cjk"] += 1
        elif 0x0600 <= code <= 0x06FF:
            script_counts["arabic"] += 1
        elif 0x0400 <= code <= 0x04FF:
            script_counts["cyrillic"] += 1
        elif code < 128:
            script_counts["latin"] += 1
        else:
            name = unicodedata.name(ch, "")
            if "LATIN" in name:
                script_counts["non_ascii_latin"] += 1

    total = len(alpha_chars)
    for script, code in (
        ("devanagari", "hi/mr"),
        ("cjk", "cjk"),
        ("arabic", "ar"),
        ("cyrillic", "ru/cyrl"),
    ):
        if script_counts[script] / total > 0.25:
            return code

    # Distinguish accented Latin text from plain English using stopword hits.
    words = set(re.findall(r"[a-zA-Z]+", sample.lower()))
    en_stops = {"the", "and", "of", "to", "in", "is", "for", "with", "that", "on", "as", "are"}
    if script_counts["non_ascii_latin"] / total > 0.03 and len(words & en_stops) < 3:
        return "latin-non-en"
    if len(words) >= 8 and len(words & en_stops) == 0:
        return "non-en"
    return "en"


def format_location(metadata: dict[str, object]) -> str:
    """Build a human-readable citation location string from chunk metadata."""
    parts: list[str] = []
    if metadata.get("page_number"):
        parts.append(f"Page {metadata['page_number']}")
    if metadata.get("slide_number"):
        parts.append(f"Slide {metadata['slide_number']}")
    if metadata.get("sheet_name"):
        parts.append(f"Sheet: {metadata['sheet_name']}")
    if metadata.get("section"):
        section = str(metadata["section"]).strip()
        if section:
            parts.append(f"Section: {section[:60]}")
    if metadata.get("row_range"):
        parts.append(f"Rows {metadata['row_range']}")
    if not parts:
        chunk_idx = metadata.get("chunk_index")
        if chunk_idx is not None:
            parts.append(f"Chunk {int(chunk_idx) + 1}")
        else:
            parts.append("Full document")
    return " | ".join(parts)


def make_snippet(text: str, max_chars: int = 240) -> str:
    """Trim a chunk into a clean single-paragraph preview snippet for citations."""
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    trimmed = compact[: max_chars - 3].rsplit(" ", 1)[0]
    return (trimmed or compact[: max_chars - 3]) + "..."


def format_context_block(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as numbered XML-delimited data blocks for the LLM."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        file_name = chunk.metadata.get("file_name", "unknown")
        location = format_location(chunk.metadata)
        blocks.append(
            f"[Source {idx}] (File: {file_name} | {location})\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def sanitize_filename(file_name: str) -> str:
    """Strip directory traversal components from uploaded filenames."""
    return Path(file_name).name.replace("\x00", "")
