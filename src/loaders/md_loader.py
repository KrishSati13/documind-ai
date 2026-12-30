"""Markdown (.md) loader that splits on headings to keep section metadata."""

from __future__ import annotations

import re
from pathlib import Path

from src.loaders.base import BaseLoader, ProgressCallback
from src.loaders.txt_loader import read_text_with_fallback
from src.models import CorruptedDocumentError, DocumentSegment, ParsedDocument
from src.utils import clean_text

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class MarkdownLoader(BaseLoader):
    """Parse Markdown files into heading-labeled sections."""

    supported_extensions = (".md",)

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)
        try:
            raw = read_text_with_fallback(file_path)
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not read Markdown file '{file_path.name}': {exc}"
            ) from exc

        segments: list[DocumentSegment] = []
        current_section = "Overview"
        lines_buf: list[str] = []

        def flush() -> None:
            text = clean_text("\n".join(lines_buf))
            if text:
                segments.append(
                    DocumentSegment(
                        text=text,
                        metadata={
                            "file_name": file_path.name,
                            "file_type": "md",
                            "section": current_section,
                            "ocr_used": False,
                        },
                    )
                )
            lines_buf.clear()

        in_code_fence = False
        for line in raw.splitlines():
            if line.strip().startswith("```"):
                in_code_fence = not in_code_fence
                lines_buf.append(line)
                continue
            if not in_code_fence:
                match = _HEADING_RE.match(line)
                if match:
                    flush()
                    current_section = match.group(2).strip()[:100]
            lines_buf.append(line)
        flush()

        if progress_cb:
            progress_cb(1.0, f"Parsed {len(segments)} Markdown section(s)")

        return self._finalize(
            file_path,
            file_type="md",
            segments=segments,
            page_count=len(segments),
        )
