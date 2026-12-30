"""Plain text (.txt) loader with UTF-8/fallback decoding."""

from __future__ import annotations

from pathlib import Path

from src.loaders.base import BaseLoader, ProgressCallback
from src.models import CorruptedDocumentError, DocumentSegment, ParsedDocument
from src.utils import clean_text


def read_text_with_fallback(file_path: Path) -> str:
    """Decode text using UTF-8 first, then fall back to Latin-1 for legacy files."""
    raw = file_path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "utf-16"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


class TXTLoader(BaseLoader):
    """Load plain text files as a single logical segment (chunked downstream)."""

    supported_extensions = (".txt",)

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)
        try:
            text = clean_text(read_text_with_fallback(file_path))
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not read text file '{file_path.name}': {exc}"
            ) from exc

        if progress_cb:
            progress_cb(1.0, "Parsed plain text file")

        segments = [
            DocumentSegment(
                text=text,
                metadata={
                    "file_name": file_path.name,
                    "file_type": "txt",
                    "ocr_used": False,
                },
            )
        ] if text else []

        return self._finalize(file_path, file_type="txt", segments=segments, page_count=1)
