"""Excel (.xlsx) loader reading every worksheet with sheet_name metadata."""

from __future__ import annotations

from pathlib import Path

import openpyxl

from src.loaders.base import BaseLoader, ProgressCallback
from src.models import CorruptedDocumentError, DocumentSegment, ParsedDocument
from src.utils import format_table_as_text

ROWS_PER_SEGMENT = 25


class XLSXLoader(BaseLoader):
    """Extract tables from every sheet of an XLSX workbook, preserving sheet names."""

    supported_extensions = (".xlsx",)

    def load(
        self,
        file_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> ParsedDocument:
        self.validate_file(file_path)

        try:
            # read_only=True streams large workbooks with lower memory footprint.
            workbook = openpyxl.load_workbook(
                str(file_path), data_only=True, read_only=True
            )
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not parse XLSX '{file_path.name}': {exc}"
            ) from exc

        try:
            sheet_names = workbook.sheetnames
            total_sheets = max(len(sheet_names), 1)
            segments: list[DocumentSegment] = []

            for s_idx, sheet_name in enumerate(sheet_names, start=1):
                if progress_cb:
                    progress_cb(
                        s_idx / total_sheets,
                        f"Parsing sheet '{sheet_name}' ({s_idx}/{total_sheets})",
                    )

                sheet = workbook[sheet_name]
                rows = [
                    list(row)
                    for row in sheet.iter_rows(values_only=True)
                    if any(cell is not None and str(cell).strip() != "" for cell in row)
                ]
                if not rows:
                    continue

                header = rows[0]
                data_rows = rows[1:]
                if not data_rows:
                    md_table = format_table_as_text([header])
                    if md_table:
                        segments.append(
                            DocumentSegment(
                                text=f"[Sheet: {sheet_name}]\n{md_table}",
                                metadata={
                                    "file_name": file_path.name,
                                    "file_type": "xlsx",
                                    "sheet_name": sheet_name,
                                    "row_range": "1-1",
                                    "ocr_used": False,
                                },
                            )
                        )
                    continue

                for start in range(0, len(data_rows), ROWS_PER_SEGMENT):
                    batch = data_rows[start : start + ROWS_PER_SEGMENT]
                    row_start = start + 2
                    row_end = start + len(batch) + 1
                    md_table = format_table_as_text([header] + batch)
                    if md_table:
                        segments.append(
                            DocumentSegment(
                                text=f"[Sheet: {sheet_name} | Rows {row_start}-{row_end}]\n{md_table}",
                                metadata={
                                    "file_name": file_path.name,
                                    "file_type": "xlsx",
                                    "sheet_name": sheet_name,
                                    "row_range": f"{row_start}-{row_end}",
                                    "ocr_used": False,
                                },
                            )
                        )

            return self._finalize(
                file_path,
                file_type="xlsx",
                segments=segments,
                page_count=len(sheet_names),
            )
        finally:
            workbook.close()
