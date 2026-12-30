"""HTML loader stripping boilerplate scripts/styles while preserving headings and tables."""

from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup, Tag

from src.loaders.base import BaseLoader, ProgressCallback
from src.loaders.txt_loader import read_text_with_fallback
from src.models import CorruptedDocumentError, DocumentSegment, ParsedDocument
from src.utils import clean_text, format_table_as_text


class HTMLLoader(BaseLoader):
    """Extract structured sections and tables from HTML files."""

    supported_extensions = (".html", ".htm")

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)

        try:
            raw_html = read_text_with_fallback(file_path)
            soup = BeautifulSoup(raw_html, "html.parser")
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not parse HTML '{file_path.name}': {exc}"
            ) from exc

        # Remove non-content elements so scripts, CSS, and nav bars do not pollute chunks.
        for noisy in soup(["script", "style", "noscript", "svg", "iframe", "template"]):
            noisy.decompose()

        title_tag = soup.find("title")
        doc_title = clean_text(title_tag.get_text()) if title_tag else ""
        root = soup.find("body") or soup

        segments: list[DocumentSegment] = []
        current_section = doc_title or "Page Content"
        buffer: list[str] = []

        def flush() -> None:
            text = clean_text("\n\n".join(buffer))
            if text:
                segments.append(
                    DocumentSegment(
                        text=text,
                        metadata={
                            "file_name": file_path.name,
                            "file_type": "html",
                            "section": current_section[:100],
                            "ocr_used": False,
                        },
                    )
                )
            buffer.clear()

        def walk(node: Tag) -> None:
            nonlocal current_section
            for child in node.children:
                if not isinstance(child, Tag):
                    continue
                tag = child.name.lower()
                if tag in {"h1", "h2", "h3", "h4"}:
                    heading_text = clean_text(child.get_text(" ", strip=True))
                    if heading_text:
                        flush()
                        current_section = heading_text[:100]
                        buffer.append(f"## {heading_text}")
                elif tag == "table":
                    rows: list[list[str]] = []
                    for tr in child.find_all("tr"):
                        cells = [
                            clean_text(cell.get_text(" ", strip=True))
                            for cell in tr.find_all(["th", "td"])
                        ]
                        if any(cells):
                            rows.append(cells)
                    md_table = format_table_as_text(rows)
                    if md_table:
                        buffer.append(f"[Table]\n{md_table}")
                elif tag in {"p", "li", "blockquote", "pre"}:
                    txt = clean_text(child.get_text(" ", strip=True))
                    if txt:
                        prefix = "- " if tag == "li" else ""
                        buffer.append(f"{prefix}{txt}")
                else:
                    walk(child)

        walk(root)
        flush()

        # Fallback for pages whose text sits directly inside bare <div>/<body> tags.
        if not segments:
            fallback_text = clean_text(root.get_text("\n", strip=True))
            if fallback_text:
                segments.append(
                    DocumentSegment(
                        text=fallback_text,
                        metadata={
                            "file_name": file_path.name,
                            "file_type": "html",
                            "section": current_section[:100],
                            "ocr_used": False,
                        },
                    )
                )

        if progress_cb:
            progress_cb(1.0, f"Parsed {len(segments)} HTML section(s)")

        return self._finalize(
            file_path,
            file_type="html",
            segments=segments,
            page_count=len(segments),
        )
