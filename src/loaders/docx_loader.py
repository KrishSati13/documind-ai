"""DOCX loader preserving heading context and converting tables to readable text."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import docx
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.loaders.base import BaseLoader, ProgressCallback
from src.models import CorruptedDocumentError, DocumentSegment, ParsedDocument
from src.utils import clean_text, format_table_as_text


def _iter_block_items(document: docx.document.Document) -> Iterator[Paragraph | Table]:
    """Yield paragraphs and tables in the exact visual order they appear in the DOCX."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


class DOCXLoader(BaseLoader):
    """Extract ordered prose, headings, and Markdown tables from Word documents."""

    supported_extensions = (".docx",)

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)

        try:
            document = docx.Document(str(file_path))
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not parse DOCX '{file_path.name}': {exc}"
            ) from exc

        blocks = list(_iter_block_items(document))
        total = max(len(blocks), 1)
        segments: list[DocumentSegment] = []
        current_section = "Introduction"
        buffer: list[str] = []

        def flush_buffer() -> None:
            text = clean_text("\n\n".join(buffer))
            if text:
                segments.append(
                    DocumentSegment(
                        text=text,
                        metadata={
                            "file_name": file_path.name,
                            "file_type": "docx",
                            "section": current_section,
                            "ocr_used": False,
                        },
                    )
                )
            buffer.clear()

        for idx, block in enumerate(blocks, start=1):
            if progress_cb and idx % 10 == 0:
                progress_cb(idx / total, f"Parsing DOCX block {idx}/{total}")

            if isinstance(block, Paragraph):
                text = clean_text(block.text)
                if not text:
                    continue
                style_name = (block.style.name if block.style else "") or ""
                if style_name.lower().startswith("heading") or style_name.lower() == "title":
                    flush_buffer()
                    current_section = text[:100]
                    buffer.append(f"## {text}")
                else:
                    buffer.append(text)
            elif isinstance(block, Table):
                rows = [[cell.text.strip() for cell in row.cells] for row in block.rows]
                md_table = format_table_as_text(rows)
                if md_table:
                    buffer.append(f"[Table]\n{md_table}")

        flush_buffer()

        if progress_cb:
            progress_cb(1.0, f"Parsed {len(segments)} section(s) from DOCX")

        return self._finalize(
            file_path,
            file_type="docx",
            segments=segments,
            page_count=len(segments),
        )
