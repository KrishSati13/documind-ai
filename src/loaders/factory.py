"""Factory dispatching file extensions to the appropriate format loader."""

from __future__ import annotations

from pathlib import Path

from src.config import SUPPORTED_EXTENSIONS, AppConfig
from src.loaders.base import BaseLoader, ProgressCallback
from src.loaders.csv_loader import CSVLoader
from src.loaders.docx_loader import DOCXLoader
from src.loaders.html_loader import HTMLLoader
from src.loaders.image_loader import ImageLoader
from src.loaders.md_loader import MarkdownLoader
from src.loaders.pdf_loader import PDFLoader
from src.loaders.pptx_loader import PPTXLoader
from src.loaders.txt_loader import TXTLoader
from src.loaders.xlsx_loader import XLSXLoader
from src.models import ParsedDocument, UnsupportedFileTypeError

_LOADER_REGISTRY: dict[str, type[BaseLoader]] = {
    ".pdf": PDFLoader,
    ".docx": DOCXLoader,
    ".pptx": PPTXLoader,
    ".txt": TXTLoader,
    ".md": MarkdownLoader,
    ".csv": CSVLoader,
    ".xlsx": XLSXLoader,
    ".html": HTMLLoader,
    ".htm": HTMLLoader,
    ".png": ImageLoader,
    ".jpg": ImageLoader,
    ".jpeg": ImageLoader,
}


def get_loader(file_path: Path | str, config: AppConfig) -> BaseLoader:
    """Return the loader instance for file_path or raise UnsupportedFileTypeError."""
    suffix = Path(file_path).suffix.lower()
    loader_cls = _LOADER_REGISTRY.get(suffix)
    if loader_cls is None:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix or '(no extension)'}'. "
            f"DocuMind AI supports only: {supported}."
        )
    return loader_cls(config)


def load_document(
    file_path: Path | str,
    config: AppConfig,
    progress_cb: ProgressCallback | None = None,
) -> ParsedDocument:
    """Convenience entry point that picks the right loader and parses the document."""
    path = Path(file_path)
    loader = get_loader(path, config)
    return loader.load(path, progress_cb=progress_cb)
