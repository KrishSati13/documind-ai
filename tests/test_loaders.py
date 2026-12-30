"""Unit tests for all document loaders, OCR paths, and edge-case error handling."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import fitz
import pytest
from openpyxl import Workbook
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches

from src.config import PROJECT_ROOT, AppConfig
from src.loaders import load_document
from src.models import (
    CorruptedDocumentError,
    EmptyDocumentError,
    PasswordProtectedError,
    UnsupportedFileTypeError,
)

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_docs"


@pytest.fixture
def cfg(tmp_path: Path) -> AppConfig:
    return AppConfig(
        chroma_persist_dir=tmp_path / "chroma",
        registry_path=tmp_path / "registry.json",
    )


def test_pdf_loader_text_and_tables(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "nova_handbook.pdf", cfg)
    assert parsed.file_type == "pdf"
    assert parsed.page_count == 3
    assert parsed.segments[0].metadata["page_number"] == 1
    assert "remote" in parsed.full_text.lower()
    # Table extraction from page 2 must capture allowance rows.
    assert "22 working days" in parsed.full_text
    assert "16 paid weeks" in parsed.full_text


def test_pdf_loader_scanned_ocr(cfg: AppConfig, tmp_path: Path) -> None:
    # Build a rasterized (image-only) PDF page so PyMuPDF extracts 0 text chars.
    img = Image.new("RGB", (900, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 100), "SCANNED POLICY CODE 99881", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    pdf_path = tmp_path / "scanned.pdf"
    doc = fitz.open()
    page = doc.new_page(width=600, height=200)
    page.insert_image(fitz.Rect(0, 0, 600, 200), stream=buf.getvalue())
    doc.save(str(pdf_path))
    doc.close()

    parsed = load_document(pdf_path, cfg)
    assert parsed.ocr_pages == 1
    assert parsed.segments[0].metadata["ocr_used"] is True
    assert "99881" in parsed.full_text


def test_pdf_password_protected(cfg: AppConfig, tmp_path: Path) -> None:
    locked = tmp_path / "secret.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Top secret text.")
    doc.save(
        str(locked),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()

    with pytest.raises(PasswordProtectedError):
        load_document(locked, cfg)


def test_docx_loader_headings_and_tables(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "product_roadmap.docx", cfg)
    assert parsed.file_type == "docx"
    sections = {seg.metadata.get("section") for seg in parsed.segments}
    assert "Delivery Milestones" in sections
    assert "Pricing Tiers" in sections
    assert "Maya Lin" in parsed.full_text
    assert "$899" in parsed.full_text


def test_pptx_loader_slides_notes_and_table(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "q4_board_deck.pptx", cfg)
    assert parsed.file_type == "pptx"
    assert parsed.page_count == 3
    slide_nums = [seg.metadata["slide_number"] for seg in parsed.segments]
    assert slide_nums == [1, 2, 3]
    assert "$21.8M" in parsed.full_text
    assert "North America" in parsed.full_text  # from speaker notes


def test_pptx_image_only_slide_ocr(cfg: AppConfig, tmp_path: Path) -> None:
    img_path = tmp_path / "slide_img.png"
    img = Image.new("RGB", (900, 280), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 100), "SLIDE OCR TOKEN 7742", fill="black")
    img.save(str(img_path))

    deck_path = tmp_path / "image_slide.pptx"
    prs = Presentation()
    blank = prs.slides.add_slide(prs.slide_layouts[6])
    blank.shapes.add_picture(str(img_path), Inches(0.5), Inches(1), width=Inches(8))
    prs.save(str(deck_path))

    parsed = load_document(deck_path, cfg)
    assert parsed.ocr_pages == 1
    assert "7742" in parsed.full_text


def test_txt_loader(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "incident_runbook.txt", cfg)
    assert parsed.file_type == "txt"
    assert "SEV-1" in parsed.full_text
    assert "5 minutes" in parsed.full_text


def test_md_loader_sections(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "rag_release_notes.md", cfg)
    assert parsed.file_type == "md"
    sections = {seg.metadata.get("section") for seg in parsed.segments}
    assert "Highlights" in sections
    assert "Reciprocal Rank Fusion" in parsed.full_text


def test_csv_loader_headers_and_rows(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "regional_sales.csv", cfg)
    assert parsed.file_type == "csv"
    assert "| Region |" in parsed.full_text
    assert "12400000" in parsed.full_text


def test_xlsx_loader_sheet_metadata(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "department_budget.xlsx", cfg)
    assert parsed.file_type == "xlsx"
    assert parsed.segments[0].metadata["sheet_name"] == "Budget_2026"
    assert "9200000" in parsed.full_text


def test_html_loader_strips_scripts(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "faq_portal.html", cfg)
    assert parsed.file_type == "html"
    assert "should not appear" not in parsed.full_text
    assert "prorated refund" in parsed.full_text
    sections = {seg.metadata.get("section") for seg in parsed.segments}
    assert "Refund Policy" in sections


def test_image_loader_ocr(cfg: AppConfig) -> None:
    parsed = load_document(SAMPLE_DIR / "scanned_invoice.png", cfg)
    assert parsed.ocr_pages == 1
    assert parsed.segments[0].metadata["ocr_used"] is True
    assert "CS-2026-4419" in parsed.full_text or "4419" in parsed.full_text
    assert "6,343.45" in parsed.full_text or "6343" in parsed.full_text


def test_unsupported_file_type(cfg: AppConfig, tmp_path: Path) -> None:
    bad = tmp_path / "archive.zip"
    bad.write_bytes(b"PK\x03\x04")
    with pytest.raises(UnsupportedFileTypeError):
        load_document(bad, cfg)


def test_empty_file_rejected(cfg: AppConfig, tmp_path: Path) -> None:
    empty = tmp_path / "blank.txt"
    empty.write_bytes(b"")
    with pytest.raises(EmptyDocumentError):
        load_document(empty, cfg)


def test_corrupted_pdf_rejected(cfg: AppConfig, tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.pdf"
    corrupt.write_bytes(b"not a real pdf binary header")
    with pytest.raises(CorruptedDocumentError):
        load_document(corrupt, cfg)


def test_non_english_detection_warning(cfg: AppConfig, tmp_path: Path) -> None:
    hi = tmp_path / "hindi.txt"
    hi.write_text(
        "यह एक परीक्षण दस्तावेज़ है जो हिंदी भाषा में लिखा गया है और नीतियों को समझाता है।",
        encoding="utf-8",
    )
    parsed = load_document(hi, cfg)
    assert parsed.language == "hi/mr"
    assert any("non-English" in w for w in parsed.warnings)
