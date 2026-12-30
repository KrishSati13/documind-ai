"""CSV loader converting rows into readable table segments with header context."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from src.loaders.base import BaseLoader, ProgressCallback
from src.loaders.txt_loader import read_text_with_fallback
from src.models import CorruptedDocumentError, DocumentSegment, ParsedDocument
from src.utils import format_table_as_text

ROWS_PER_SEGMENT = 25


class CSVLoader(BaseLoader):
    """Load CSV files while repeating the column header on every row batch.

    Repeating headers ensures later chunks remain self-contained so the LLM
    knows which column each number belongs to during retrieval.
    """

    supported_extensions = (".csv",)

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)

        try:
            text = read_text_with_fallback(file_path)
            reader = csv.reader(io.StringIO(text))
            rows = [r for r in reader if any(cell.strip() for cell in r)]
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not parse CSV '{file_path.name}': {exc}"
            ) from exc

        if not rows:
            return self._finalize(file_path, file_type="csv", segments=[])

        header = rows[0]
        data_rows = rows[1:]
        segments: list[DocumentSegment] = []

        if not data_rows:
            table_text = format_table_as_text([header])
            segments.append(
                DocumentSegment(
                    text=table_text,
                    metadata={
                        "file_name": file_path.name,
                        "file_type": "csv",
                        "row_range": "1-1",
                        "ocr_used": False,
                    },
                )
            )
        else:
            total = len(data_rows)
            for start in range(0, total, ROWS_PER_SEGMENT):
                batch = data_rows[start : start + ROWS_PER_SEGMENT]
                row_start = start + 2  # 1-indexed including header row
                row_end = start + len(batch) + 1
                md_table = format_table_as_text([header] + batch)
                if md_table:
                    segments.append(
                        DocumentSegment(
                            text=f"[CSV Table Rows {row_start}-{row_end}]\n{md_table}",
                            metadata={
                                "file_name": file_path.name,
                                "file_type": "csv",
                                "row_range": f"{row_start}-{row_end}",
                                "ocr_used": False,
                            },
                        )
                    )
                if progress_cb:
                    progress_cb(
                        min((start + len(batch)) / total, 1.0),
                        f"Parsing CSV rows {row_start}-{row_end}",
                    )

        return self._finalize(
            file_path,
            file_type="csv",
            segments=segments,
            page_count=len(segments),
        )
