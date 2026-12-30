"""Build polished, self-contained offline PDFs from Markdown sources via WeasyPrint.

Usage (macOS arm64 Homebrew libs):
    DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib .venv/bin/python docs/build_pdf.py

Outputs:
    docs/DocuMind_AI_Interview_Guide.pdf
    docs/DocuMind_AI_Cheat_Sheet.pdf
"""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter

DOCS_DIR = Path(__file__).resolve().parent


def _replace_math_with_readable_html(md_text: str) -> str:
    """Convert inline/display LaTeX expressions in the Markdown into clean styled HTML."""
    replacements = {
        r"$$\text{cosine\_sim}(A, B) = \frac{A \cdot B}{\|A\|\,\|B\|}$$": (
            '<div class="formula-box">cosine_sim(A, B) = (A · B) / (‖A‖ × ‖B‖)</div>'
        ),
        r"$$\text{RRF}(d) = \sum_{i} \frac{1}{k_{\text{rrf}} + \text{rank}_i(d)} \quad (k_{\text{rrf}} = 60)$$": (
            '<div class="formula-box">RRF(d) = Σ<sub>i</sub> 1 / (k<sub>rrf</sub> + rank<sub>i</sub>(d)) &nbsp;&nbsp; (where k<sub>rrf</sub> = 60)</div>'
        ),
        r"$\text{MRR} = \frac{1}{|Q|} \sum \frac{1}{\text{rank}_i}$": (
            '<span class="inline-formula">MRR = (1 / |Q|) · Σ (1 / rank<sub>i</sub>)</span>'
        ),
        r"$\cos(\theta) = \frac{A \cdot B}{\|A\|\|B\|}$": (
            '<span class="inline-formula">cos(θ) = (A · B) / (‖A‖·‖B‖)</span>'
        ),
        r"$\text{RRF}(d) = \sum_{i} \frac{1}{60 + \text{rank}_i(d)}$": (
            '<span class="inline-formula">RRF(d) = Σ<sub>i</sub> 1 / (60 + rank<sub>i</sub>(d))</span>'
        ),
        r"$\text{MRR}:$": "MRR:",
        r"$\frac{1}{|Q|} \sum \frac{1}{\text{rank}_i}$": (
            '<span class="inline-formula">(1 / |Q|) · Σ (1 / rank<sub>i</sub>)</span>'
        ),
        r"$= 1 - \cos(\theta)$": "= 1 − cos(θ)",
        r"$1 - \text{cosine\_sim}$": "1 − cosine_sim",
        r"$O(N)$": "<em>O(N)</em>",
        r"$O(\log N)$": "<em>O(log N)</em>",
        r"\$0": "$0",
    }
    out = md_text
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    # Convert escaped literal dollars cleanly for prose prices.
    out = out.replace(r"\$", "$")
    return out


def _transform_callouts(html: str) -> str:
    """Turn blockquotes starting with Interview Tip / Common Mistake / pitch into styled cards."""
    patterns = [
        (
            re.compile(r"<blockquote>\s*<p><strong>Interview Tip:</strong>(.*?)</p>\s*</blockquote>", re.DOTALL),
            r'<div class="callout callout-tip"><div class="callout-title">Interview Tip</div><p>\1</p></div>',
        ),
        (
            re.compile(r"<blockquote>\s*<p><strong>Common Mistake:</strong>(.*?)</p>\s*</blockquote>", re.DOTALL),
            r'<div class="callout callout-warn"><div class="callout-title">Common Mistake</div><p>\1</p></div>',
        ),
        (
            re.compile(r"<blockquote>\s*<p><strong>One-Page Cheat Sheet:</strong>(.*?)</p>\s*</blockquote>", re.DOTALL),
            r'<div class="callout callout-info"><div class="callout-title">Quick Revision Companion</div><p>\1</p></div>',
        ),
        (
            re.compile(r"<blockquote>\s*<p><strong>60-Second Pitch:</strong>(.*?)</p>\s*</blockquote>", re.DOTALL),
            r'<div class="callout callout-tip"><div class="callout-title">60-Second Pitch</div><p>\1</p></div>',
        ),
    ]
    for pat, repl in patterns:
        html = pat.sub(repl, html)
    return html


def _build_toc_html(html: str) -> str:
    """Extract H2/H3 headings with IDs into a clickable TOC with automatic PDF page numbers."""
    headings = re.findall(r'<(h[23])\s+id="([^"]+)">(.*?)</\1>', html)
    items = []
    for tag, hid, title in headings:
        clean_title = re.sub(r"<[^>]+>", "", title)
        if clean_title.lower() == "table of contents":
            continue
        cls = "toc-h2" if tag == "h2" else "toc-h3"
        items.append(f'<li class="{cls}"><a href="#{hid}">{clean_title}</a></li>')
    return '<div class="toc-page"><h2 class="toc-title">Table of Contents</h2><ul class="toc-list">' + "".join(items) + "</ul></div>"


def _guide_css(pygments_css: str) -> str:
    return f"""
@page {{
    size: A4;
    margin: 20mm 16mm 19mm 16mm;
    @top-left {{
        content: "DocuMind AI — Interview Masterclass";
        font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
        font-size: 8.2pt;
        color: #64748B;
        border-bottom: 0.5pt solid #E2E8F0;
        padding-bottom: 4pt;
    }}
    @top-right {{
        content: "RAG Engineering Guide";
        font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
        font-size: 8.2pt;
        color: #64748B;
        border-bottom: 0.5pt solid #E2E8F0;
        padding-bottom: 4pt;
    }}
    @bottom-left {{
        content: "Self-contained offline edition";
        font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
        font-size: 8pt;
        color: #94A3B8;
    }}
    @bottom-right {{
        content: "Page " counter(page) " of " counter(pages);
        font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
        font-size: 8.5pt;
        font-weight: 600;
        color: #334155;
    }}
}}
@page cover {{
    margin: 0;
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
}}

* {{ box-sizing: border-box; }}
body {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Arial", sans-serif;
    font-size: 11pt;
    line-height: 1.5;
    color: #1E293B;
    margin: 0;
}}

/* Cover Page */
.cover-page {{
    page: cover;
    page-break-after: always;
    height: 297mm;
    width: 210mm;
    background: linear-gradient(155deg, #0F172A 0%, #1E293B 55%, #312E81 100%);
    color: #FFFFFF;
    padding: 36mm 22mm 28mm 22mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.cover-badge {{
    display: inline-block;
    background: rgba(99, 102, 241, 0.28);
    border: 1px solid rgba(165, 180, 252, 0.5);
    color: #C7D2FE;
    padding: 5pt 12pt;
    border-radius: 999px;
    font-size: 9pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-weight: 700;
}}
.cover-title {{
    font-size: 38pt;
    line-height: 1.08;
    font-weight: 800;
    margin: 18pt 0 12pt 0;
    letter-spacing: -0.02em;
}}
.cover-subtitle {{
    font-size: 15pt;
    line-height: 1.45;
    color: #CBD5E1;
    max-width: 150mm;
    margin: 0 0 14pt 0;
}}
.cover-desc {{
    font-size: 11pt;
    color: #94A3B8;
    max-width: 145mm;
    line-height: 1.55;
}}
.cover-stats {{
    display: table;
    width: 100%;
    border-collapse: separate;
    border-spacing: 8pt 0;
    margin: 22pt 0;
}}
.cover-stat {{
    display: table-cell;
    width: 25%;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 8pt;
    padding: 12pt 10pt;
    text-align: center;
}}
.cover-stat-val {{
    font-size: 17pt;
    font-weight: 800;
    color: #A5B4FC;
}}
.cover-stat-lbl {{
    font-size: 7.8pt;
    color: #CBD5E1;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 4pt;
}}
.cover-footer {{
    border-top: 1px solid rgba(255, 255, 255, 0.18);
    padding-top: 12pt;
    font-size: 9.5pt;
    color: #CBD5E1;
}}

/* TOC */
.toc-page {{
    page-break-after: always;
}}
.toc-title {{
    font-size: 20pt;
    color: #0F172A;
    border-bottom: 2.5pt solid #4338CA;
    padding-bottom: 6pt;
    margin-top: 0;
}}
.toc-list {{
    list-style: none;
    padding: 0;
    margin: 12pt 0 0 0;
}}
.toc-list li {{
    margin: 0;
    padding: 1.5pt 0;
}}
.toc-h2 {{
    font-weight: 700;
    font-size: 9.8pt;
    margin-top: 5pt !important;
    color: #0F172A;
}}
.toc-h3 {{
    font-size: 8.6pt;
    padding-left: 12pt !important;
    color: #475569;
}}
.toc-list a {{
    text-decoration: none;
    color: inherit;
    display: block;
}}
.toc-list a::after {{
    content: leader('.') target-counter(attr(href), page);
    color: #64748B;
    font-weight: 400;
}}

/* Headings */
h1 {{ font-size: 22pt; color: #0F172A; margin-top: 0; }}
h2 {{
    font-size: 15.5pt;
    color: #0F172A;
    border-bottom: 2pt solid #4338CA;
    padding-bottom: 4pt;
    margin-top: 20pt;
    margin-bottom: 10pt;
    page-break-after: avoid;
}}
h3 {{
    font-size: 12pt;
    color: #312E81;
    margin-top: 14pt;
    margin-bottom: 5pt;
    page-break-after: avoid;
}}
p {{ margin: 0 0 7.5pt 0; text-align: left; }}
ul, ol {{ margin: 4pt 0 8pt 0; padding-left: 18pt; }}
li {{ margin-bottom: 3.5pt; }}
hr {{ border: none; border-top: 1pt solid #E2E8F0; margin: 14pt 0; }}

/* Images / Diagrams */
img {{
    display: block;
    max-width: 100%;
    height: auto;
    margin: 10pt auto 12pt auto;
    border: 0.75pt solid #E2E8F0;
    border-radius: 6pt;
    padding: 4pt;
    background: #FFFFFF;
    page-break-inside: avoid;
}}

/* Code */
code {{
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 8.6pt;
    background: #F1F5F9;
    color: #0F172A;
    padding: 1pt 3.5pt;
    border-radius: 3pt;
    word-break: break-word;
}}
.codehilite, pre {{
    background: #0F172A !important;
    color: #E2E8F0 !important;
    border-radius: 6pt;
    padding: 9pt 11pt;
    margin: 8pt 0 10pt 0;
    font-size: 8.4pt;
    line-height: 1.45;
    white-space: pre-wrap;
    word-break: break-word;
    overflow-wrap: anywhere;
    page-break-inside: avoid;
}}
.codehilite code, pre code {{
    background: transparent !important;
    color: inherit !important;
    padding: 0;
    font-size: 8.4pt;
}}

/* Formulas */
.formula-box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 3.5pt solid #4338CA;
    padding: 7pt 12pt;
    margin: 8pt 0;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 11pt;
    color: #0F172A;
    text-align: center;
    page-break-inside: avoid;
}}
.inline-formula {{
    font-family: Georgia, "Times New Roman", serif;
    background: #F8FAFC;
    padding: 0.5pt 3pt;
    border-radius: 2pt;
}}

/* Tables */
table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9pt 0 12pt 0;
    font-size: 8.6pt;
    table-layout: fixed;
    word-wrap: break-word;
    page-break-inside: auto;
}}
thead {{ display: table-header-group; }}
tr {{ page-break-inside: avoid; }}
th {{
    background: #0F172A;
    color: #FFFFFF;
    font-weight: 700;
    text-align: left;
    padding: 6pt 7pt;
    border: 0.5pt solid #0F172A;
}}
td {{
    padding: 5pt 7pt;
    border: 0.5pt solid #CBD5E1;
    vertical-align: top;
    line-height: 1.38;
}}
tbody tr:nth-child(even) td {{ background: #F8FAFC; }}

/* Blockquotes & Callouts */
blockquote {{
    border-left: 3.5pt solid #64748B;
    background: #F8FAFC;
    margin: 8pt 0 10pt 0;
    padding: 7pt 12pt;
    color: #334155;
    border-radius: 0 5pt 5pt 0;
    page-break-inside: avoid;
}}
.callout {{
    margin: 9pt 0 11pt 0;
    padding: 8pt 12pt;
    border-radius: 6pt;
    page-break-inside: avoid;
}}
.callout p {{ margin: 2pt 0 0 0; font-size: 9.8pt; }}
.callout-title {{
    font-size: 8.4pt;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 3pt;
}}
.callout-tip {{
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-left: 4pt solid #4338CA;
    color: #1E1B4B;
}}
.callout-tip .callout-title {{ color: #4338CA; }}
.callout-warn {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4pt solid #B45309;
    color: #451A03;
}}
.callout-warn .callout-title {{ color: #B45309; }}
.callout-info {{
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 4pt solid #0F766E;
    color: #134E4A;
}}
.callout-info .callout-title {{ color: #0F766E; }}

{pygments_css}
"""


def _cheat_sheet_css() -> str:
    return """
@page {
    size: A4;
    margin: 9mm 11mm 9mm 11mm;
    @bottom-left {
        content: "DocuMind AI — Last-Minute Interview Cheat Sheet";
        font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
        font-size: 7pt;
        color: #94A3B8;
    }
    @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
        font-size: 7pt;
        color: #64748B;
        font-weight: 600;
    }
}
* { box-sizing: border-box; }
body {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.2pt;
    line-height: 1.32;
    color: #1E293B;
    margin: 0;
}
h1 {
    font-size: 15pt;
    color: #FFFFFF;
    background: linear-gradient(135deg, #0F172A, #4338CA);
    padding: 7pt 11pt;
    border-radius: 5pt;
    margin: 0 0 6pt 0;
}
h2 {
    font-size: 9.8pt;
    color: #312E81;
    border-bottom: 1.2pt solid #4338CA;
    padding-bottom: 1.5pt;
    margin: 7pt 0 3.5pt 0;
    page-break-after: avoid;
}
p { margin: 0 0 3pt 0; }
ul, ol { margin: 1.5pt 0 3.5pt 0; padding-left: 14pt; }
li { margin-bottom: 1.5pt; }
hr { border: none; border-top: 0.6pt solid #E2E8F0; margin: 4.5pt 0; }
code {
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 7.8pt;
    background: #F1F5F9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 4pt 0 6pt 0;
    font-size: 8.1pt;
}
th {
    background: #0F172A;
    color: #FFFFFF;
    padding: 3.5pt 5pt;
    text-align: left;
    border: 0.5pt solid #0F172A;
}
td {
    padding: 3pt 5pt;
    border: 0.5pt solid #CBD5E1;
}
tbody tr:nth-child(even) td { background: #F8FAFC; }
.callout {
    background: #EEF2FF;
    border: 0.75pt solid #C7D2FE;
    border-left: 3.5pt solid #4338CA;
    padding: 5.5pt 9pt;
    border-radius: 4pt;
    margin: 0 0 7pt 0;
    font-size: 8.4pt;
}
.callout-title {
    font-weight: 800;
    color: #4338CA;
    text-transform: uppercase;
    font-size: 7.5pt;
    letter-spacing: 0.05em;
    margin-bottom: 2pt;
}
.inline-formula {
    font-family: Georgia, serif;
    background: #F8FAFC;
    padding: 0.5pt 2pt;
}
"""


def build_interview_guide_pdf() -> Path:
    import weasyprint

    md_path = DOCS_DIR / "INTERVIEW_GUIDE.md"
    raw_md = md_path.read_text(encoding="utf-8")

    # Strip the Markdown TOC list (we generate a live PDF page-numbered TOC instead).
    raw_md = re.sub(
        r"## Table of Contents.*?\n---\n",
        "",
        raw_md,
        flags=re.DOTALL,
    )
    # Strip the duplicate H1 title block because we have a dedicated cover page.
    raw_md = re.sub(
        r"^# .*?\n---\n",
        "",
        raw_md,
        flags=re.DOTALL,
    )

    processed_md = _replace_math_with_readable_html(raw_md)
    body_html = markdown.markdown(
        processed_md,
        extensions=["fenced_code", "codehilite", "tables", "toc", "sane_lists"],
        extension_configs={"codehilite": {"css_class": "codehilite", "guess_lang": False}},
    )
    body_html = _transform_callouts(body_html)
    toc_html = _build_toc_html(body_html)

    today = date.today().strftime("%B %d, %Y")
    cover_html = f"""
    <div class="cover-page">
      <div>
        <span class="cover-badge">Interview Masterclass · Offline Edition</span>
        <div class="cover-title">DocuMind AI</div>
        <div class="cover-subtitle">
          A Multi-Format Document Question Answering System Using Retrieval-Augmented Generation
        </div>
        <div class="cover-desc">
          Complete beginner-to-senior interview preparation guide covering architecture,
          core RAG theory, OCR &amp; parsing, hybrid BM25 + vector search, strict grounding,
          45 tricky interview questions with model answers, file-by-file walkthrough, and demo script.
        </div>
      </div>
      <div>
        <div class="cover-stats">
          <div class="cover-stat">
            <div class="cover-stat-val">31 / 31</div>
            <div class="cover-stat-lbl">Tests Passing</div>
          </div>
          <div class="cover-stat">
            <div class="cover-stat-val">100%</div>
            <div class="cover-stat-lbl">Hit-Rate@5</div>
          </div>
          <div class="cover-stat">
            <div class="cover-stat-val">1.000</div>
            <div class="cover-stat-lbl">MRR@5</div>
          </div>
          <div class="cover-stat">
            <div class="cover-stat-val">5 / 5</div>
            <div class="cover-stat-lbl">Refusal Rate</div>
          </div>
        </div>
        <div class="cover-footer">
          <strong>Generated:</strong> {today} &nbsp;·&nbsp;
          <strong>Stack:</strong> Python · ChromaDB · sentence-transformers · BM25/RRF · Tesseract · Streamlit · Gemini / OpenAI / Ollama
        </div>
      </div>
    </div>
    """

    pygments_css = HtmlFormatter(style="monokai").get_style_defs(".codehilite")
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DocuMind AI — Interview Masterclass</title>
<style>{_guide_css(pygments_css)}</style>
</head>
<body>
{cover_html}
{toc_html}
{body_html}
</body>
</html>
"""
    build_dir = DOCS_DIR / "_build"
    build_dir.mkdir(exist_ok=True)
    (build_dir / "interview_guide.html").write_text(full_html, encoding="utf-8")

    out_pdf = DOCS_DIR / "DocuMind_AI_Interview_Guide.pdf"
    weasyprint.HTML(string=full_html, base_url=str(DOCS_DIR)).write_pdf(str(out_pdf))
    return out_pdf


def build_cheat_sheet_pdf() -> Path:
    import weasyprint

    md_path = DOCS_DIR / "CHEAT_SHEET.md"
    raw_md = _replace_math_with_readable_html(md_path.read_text(encoding="utf-8"))
    body_html = markdown.markdown(raw_md, extensions=["tables", "sane_lists"])
    body_html = _transform_callouts(body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DocuMind AI — Interview Cheat Sheet</title>
<style>{_cheat_sheet_css()}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    build_dir = DOCS_DIR / "_build"
    build_dir.mkdir(exist_ok=True)
    (build_dir / "cheat_sheet.html").write_text(full_html, encoding="utf-8")

    out_pdf = DOCS_DIR / "DocuMind_AI_Cheat_Sheet.pdf"
    weasyprint.HTML(string=full_html, base_url=str(DOCS_DIR)).write_pdf(str(out_pdf))
    return out_pdf


def main() -> None:
    if os.uname().sysname == "Darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = "/opt/homebrew/lib"

    guide = build_interview_guide_pdf()
    cheat = build_cheat_sheet_pdf()

    import fitz

    for pdf_path in (guide, cheat):
        doc = fitz.open(str(pdf_path))
        print(f"Built {pdf_path.name}: {len(doc)} page(s), {pdf_path.stat().st_size:,} bytes")
        doc.close()


if __name__ == "__main__":
    main()
