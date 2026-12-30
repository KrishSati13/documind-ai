"""Base interface and shared OCR helper for all DocuMind AI loaders."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from src.config import AppConfig
from src.models import CorruptedDocumentError, EmptyDocumentError, ParsedDocument
from src.utils import compute_file_hash, detect_language_simple

logger = logging.getLogger("documind.loaders")

ProgressCallback = Callable[[float, str], None]


def run_ocr_on_image(image: Image.Image, lang: str = "eng") -> str:
    """Run Tesseract OCR on a PIL image with lightweight contrast preprocessing."""
    import pytesseract

    # Grayscale + autocontrast measurably improves Tesseract accuracy on scans
    # and low-contrast screenshots without expensive OpenCV dependencies.
    gray = ImageOps.grayscale(image)
    enhanced = ImageOps.autocontrast(gray)
    # Upscale very small images so Tesseract's glyph segmentation stays sharp.
    width, height = enhanced.size
    if width < 800 and height < 800:
        scale = 2
        enhanced = enhanced.resize((width * scale, height * scale), Image.Resampling.LANCZOS)
    return pytesseract.image_to_string(enhanced, lang=lang).strip()


class BaseLoader(ABC):
    """Abstract base class implemented by every format-specific document loader."""

    supported_extensions: tuple[str, ...] = ()

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def validate_file(self, file_path: Path) -> None:
        """Verify file exists, is non-empty, and respects the configured size cap."""
        if not file_path.exists():
            raise CorruptedDocumentError(f"File not found: {file_path.name}")
        size_bytes = file_path.stat().st_size
        if size_bytes == 0:
            raise EmptyDocumentError(f"'{file_path.name}' is empty (0 bytes).")
        max_bytes = self.config.max_file_size_mb * 1024 * 1024
        if size_bytes > max_bytes:
            raise CorruptedDocumentError(
                f"'{file_path.name}' exceeds the {self.config.max_file_size_mb} MB limit."
            )

    def _finalize(
        self,
        file_path: Path,
        file_type: str,
        segments: list,
        *,
        page_count: int = 0,
        ocr_pages: int = 0,
        warnings: list[str] | None = None,
        file_hash: str | None = None,
    ) -> ParsedDocument:
        """Validate extracted text, detect language, and wrap into ParsedDocument."""
        non_empty = [seg for seg in segments if seg.text and seg.text.strip()]
        if not non_empty:
            raise EmptyDocumentError(
                f"No readable text could be extracted from '{file_path.name}'."
            )
        combined_sample = "\n".join(seg.text for seg in non_empty[:5])
        language = detect_language_simple(combined_sample)
        warn_list = list(warnings or [])
        if language not in {"en", "unknown"}:
            warn_list.append(
                f"Detected non-English content ({language}). Default embedding model "
                "all-MiniLM-L6-v2 works best on English; consider a multilingual model "
                "for higher accuracy."
            )
        return ParsedDocument(
            file_name=file_path.name,
            file_type=file_type,
            file_hash=file_hash or compute_file_hash(file_path),
            segments=non_empty,
            page_count=page_count or len(non_empty),
            ocr_pages=ocr_pages,
            language=language,
            warnings=warn_list,
        )

    @abstractmethod
    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        """Parse the document at file_path into segments with rich metadata."""
