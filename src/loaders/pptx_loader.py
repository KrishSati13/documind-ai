"""PPTX loader extracting slide text, tables, speaker notes, and image-slide OCR."""

from __future__ import annotations

import io
import logging
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from src.loaders.base import BaseLoader, ProgressCallback, run_ocr_on_image
from src.models import CorruptedDocumentError, DocumentSegment, ParsedDocument
from src.utils import clean_text, format_table_as_text

logger = logging.getLogger("documind.loaders.pptx")


class PPTXLoader(BaseLoader):
    """Extract text, tables, notes, and OCR fallback from PowerPoint slides."""

    supported_extensions = (".pptx",)

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)

        try:
            prs = Presentation(str(file_path))
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not parse PPTX '{file_path.name}': {exc}"
            ) from exc

        total_slides = len(prs.slides)
        segments: list[DocumentSegment] = []
        ocr_slides = 0
        warnings: list[str] = []

        for slide_idx, slide in enumerate(prs.slides, start=1):
            if progress_cb:
                progress_cb(
                    slide_idx / max(total_slides, 1),
                    f"Parsing PPTX slide {slide_idx}/{total_slides}",
                )

            title = ""
            parts: list[str] = []
            image_blobs: list[bytes] = []

            for shape in slide.shapes:
                if shape.has_text_frame:
                    txt = clean_text(shape.text_frame.text)
                    if txt:
                        if not title and slide.shapes.title == shape:
                            title = txt[:100]
                        parts.append(txt)
                elif shape.has_table:
                    rows = [
                        [cell.text.strip() for cell in row.cells]
                        for row in shape.table.rows
                    ]
                    md_table = format_table_as_text(rows)
                    if md_table:
                        parts.append(f"[Table]\n{md_table}")
                elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    try:
                        image_blobs.append(shape.image.blob)
                    except Exception:
                        pass

            # Include speaker notes because presenters often place crucial details there.
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = clean_text(slide.notes_slide.notes_text_frame.text)
                if notes:
                    parts.append(f"[Speaker Notes]\n{notes}")

            combined = clean_text("\n\n".join(parts))
            ocr_used = False

            # If a slide is mostly image-only, run OCR over embedded pictures.
            if len(combined) < self.config.ocr_min_chars_per_page and image_blobs:
                ocr_texts: list[str] = []
                for blob in image_blobs:
                    try:
                        img = Image.open(io.BytesIO(blob))
                        text = clean_text(
                            run_ocr_on_image(img, lang=self.config.ocr_language)
                        )
                        if text:
                            ocr_texts.append(text)
                    except Exception as exc:
                        logger.warning(
                            "Slide OCR failed on %s slide %d: %s",
                            file_path.name,
                            slide_idx,
                            exc,
                        )
                if ocr_texts:
                    extra = "\n\n".join(ocr_texts)
                    combined = clean_text(f"{combined}\n\n{extra}" if combined else extra)
                    ocr_used = True
                    ocr_slides += 1

            if combined:
                metadata = {
                    "file_name": file_path.name,
                    "file_type": "pptx",
                    "slide_number": slide_idx,
                    "ocr_used": ocr_used,
                }
                if title:
                    metadata["section"] = title
                segments.append(DocumentSegment(text=combined, metadata=metadata))

        if ocr_slides:
            warnings.append(
                f"Applied Tesseract OCR to {ocr_slides} image-only slide(s)."
            )

        return self._finalize(
            file_path,
            file_type="pptx",
            segments=segments,
            page_count=total_slides,
            ocr_pages=ocr_slides,
            warnings=warnings,
        )
