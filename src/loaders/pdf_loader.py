"""PDF loader supporting digital text, table extraction, and scanned-page OCR."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
from PIL import Image

from src.loaders.base import BaseLoader, ProgressCallback, run_ocr_on_image
from src.models import (
    CorruptedDocumentError,
    DocumentSegment,
    ParsedDocument,
    PasswordProtectedError,
)
from src.utils import clean_text, format_table_as_text

logger = logging.getLogger("documind.loaders.pdf")


class PDFLoader(BaseLoader):
    """Extract text, tables, and OCR fallback from PDF files page by page."""

    supported_extensions = (".pdf",)

    def _extract_tables_by_page(self, file_path: Path) -> dict[int, list[str]]:
        """Extract tables using pdfplumber, keyed by 1-indexed page number."""
        tables_map: dict[int, list[str]] = {}
        try:
            with pdfplumber.open(str(file_path)) as pdf:
                for page_idx, page in enumerate(pdf.pages, start=1):
                    raw_tables = page.extract_tables() or []
                    formatted = [
                        md for tbl in raw_tables if (md := format_table_as_text(tbl))
                    ]
                    if formatted:
                        tables_map[page_idx] = formatted
        except Exception as exc:  # pragma: no cover - defensive fallback
            # Table extraction should never abort text extraction of the whole PDF.
            logger.warning("pdfplumber table extraction skipped for %s: %s", file_path.name, exc)
        return tables_map

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)

        try:
            doc = fitz.open(str(file_path))
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not open PDF '{file_path.name}': {exc}"
            ) from exc

        try:
            if doc.needs_pass:
                raise PasswordProtectedError(
                    f"'{file_path.name}' is password-protected. Please unlock it before uploading."
                )

            total_pages = len(doc)
            if total_pages == 0:
                raise CorruptedDocumentError(f"PDF '{file_path.name}' contains zero pages.")

            # Pre-extract tables so structured data stays readable alongside prose.
            tables_map = self._extract_tables_by_page(file_path)
            segments: list[DocumentSegment] = []
            ocr_pages = 0
            warnings: list[str] = []

            for zero_idx in range(total_pages):
                page_num = zero_idx + 1
                if progress_cb:
                    progress_cb(
                        (zero_idx + 1) / total_pages,
                        f"Parsing PDF page {page_num}/{total_pages}",
                    )

                page = doc[zero_idx]
                raw_text = clean_text(page.get_text("text") or "")
                ocr_used = False

                # Hybrid check: if a page has very little selectable text, treat it as
                # scanned (or image-heavy) and run Tesseract OCR on a rendered raster.
                if len(raw_text) < self.config.ocr_min_chars_per_page:
                    try:
                        zoom = self.config.ocr_dpi / 72.0
                        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        ocr_text = clean_text(
                            run_ocr_on_image(img, lang=self.config.ocr_language)
                        )
                        if len(ocr_text) > len(raw_text):
                            raw_text = ocr_text
                            ocr_used = True
                            ocr_pages += 1
                    except Exception as exc:
                        logger.warning(
                            "OCR failed on %s page %d: %s", file_path.name, page_num, exc
                        )
                        warnings.append(f"OCR failed on page {page_num}: {exc}")

                parts = [raw_text] if raw_text else []
                if page_num in tables_map:
                    parts.append("\n\n".join(f"[Table]\n{t}" for t in tables_map[page_num]))

                combined = clean_text("\n\n".join(parts))
                if combined:
                    segments.append(
                        DocumentSegment(
                            text=combined,
                            metadata={
                                "file_name": file_path.name,
                                "file_type": "pdf",
                                "page_number": page_num,
                                "ocr_used": ocr_used,
                            },
                        )
                    )

            if ocr_pages:
                warnings.append(
                    f"Applied Tesseract OCR to {ocr_pages} scanned/low-text page(s)."
                )

            return self._finalize(
                file_path,
                file_type="pdf",
                segments=segments,
                page_count=total_pages,
                ocr_pages=ocr_pages,
                warnings=warnings,
            )
        finally:
            doc.close()
