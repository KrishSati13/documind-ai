"""Image loader (.png, .jpg, .jpeg) extracting text via Tesseract OCR."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.loaders.base import BaseLoader, ProgressCallback, run_ocr_on_image
from src.models import CorruptedDocumentError, DocumentSegment, ParsedDocument
from src.utils import clean_text


class ImageLoader(BaseLoader):
    """Extract text from scanned document images using Tesseract OCR."""

    supported_extensions = (".png", ".jpg", ".jpeg")

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)

        try:
            with Image.open(str(file_path)) as img:
                img.load()  # Force full decode to detect truncated/corrupted images early.
                if progress_cb:
                    progress_cb(0.4, f"Running Tesseract OCR on {file_path.name}")
                ocr_text = clean_text(
                    run_ocr_on_image(img.copy(), lang=self.config.ocr_language)
                )
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not open or OCR image '{file_path.name}': {exc}"
            ) from exc

        if progress_cb:
            progress_cb(1.0, "Completed image OCR")

        segments = (
            [
                DocumentSegment(
                    text=ocr_text,
                    metadata={
                        "file_name": file_path.name,
                        "file_type": file_path.suffix.lstrip(".").lower(),
                        "page_number": 1,
                        "ocr_used": True,
                    },
                )
            ]
            if ocr_text
            else []
        )

        return self._finalize(
            file_path,
            file_type=file_path.suffix.lstrip(".").lower(),
            segments=segments,
            page_count=1,
            ocr_pages=1 if ocr_text else 0,
            warnings=["Text extracted via Tesseract OCR; verify critical numbers against the original image."],
        )
