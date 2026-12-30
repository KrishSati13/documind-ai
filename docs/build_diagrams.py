"""Generate crisp, publication-quality architecture and concept diagrams as PNGs.

Using matplotlib patches guarantees reproducible, offline, vector-sharp diagrams
with zero raw Mermaid syntax anywhere inside the generated PDFs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent / "diagrams"

# Modern editorial palette matching the PDF stylesheet
NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BG_LIGHT = "#F8FAFC"
BORDER = "#CBD5E1"
INDIGO = "#4338CA"
INDIGO_BG = "#EEF2FF"
TEAL = "#0F766E"
TEAL_BG = "#F0FDFA"
AMBER = "#B45309"
AMBER_BG = "#FFFBEB"
ROSE = "#BE123C"
ROSE_BG = "#FFF1F2"
GREEN = "#15803D"
GREEN_BG = "#F0FDF4"
WHITE = "#FFFFFF"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = WHITE,
    edgecolor: str = INDIGO,
    title_color: str = NAVY,
    sub_color: str = SLATE,
    title_size: float = 9.5,
    sub_size: float = 7.6,
    lw: float = 1.6,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2
    if subtitle:
        ax.text(cx, y + h * 0.64, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * 0.30, subtitle, ha="center", va="center", fontsize=sub_size, color=sub_color, zorder=4, linespacing=1.25)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=4)


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = SLATE,
    label: str = "",
    label_offset: tuple[float, float] = (0, 0.03),
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.8",
        color=color,
        linewidth=1.5,
        linestyle=ls,
        zorder=2,
        mutation_scale=1.0,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.2, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor="none", alpha=0.92), zorder=5)


def _new_canvas(w: float, h: float, title: str, subtitle: str = "") -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(w, h), dpi=220)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.94, title, ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)
    if subtitle:
        ax.text(0.5, 0.885, subtitle, ha="center", va="center", fontsize=8.8, color=MUTED)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig, ax


def draw_ingestion_pipeline() -> None:
    fig, ax = _new_canvas(
        11.2, 4.4,
        "DocuMind AI — Document Ingestion Pipeline",
        "From multi-format file upload to persisted ChromaDB vectors and metadata registry",
    )

    # Row 1: main pipeline
    y = 0.44
    h = 0.30
    _box(ax, 0.02, y, 0.145, h, "1. File Upload", "PDF, DOCX, PPTX\nTXT, MD, CSV, XLSX\nHTML, PNG/JPG", INDIGO_BG, INDIGO)
    _box(ax, 0.195, y, 0.145, h, "2. Validate & Hash", "Size / ext check\nSHA-256 dedup\nLock detection", AMBER_BG, AMBER)
    _box(ax, 0.37, y, 0.165, h, "3. Format Factory", "PyMuPDF + pdfplumber\npython-docx / pptx\nbs4 / openpyxl / csv", TEAL_BG, TEAL)
    _box(ax, 0.565, y, 0.145, h, "4. Chunker", "Recursive split\n800 chars, 150 overlap\nKeep all metadata", INDIGO_BG, INDIGO)
    _box(ax, 0.74, y, 0.115, h, "5. Embedder", "all-MiniLM\nL6-v2 (384d)\nNormalized", GREEN_BG, GREEN)
    _box(ax, 0.88, y, 0.105, h, "6. ChromaDB", "1 collection\nper doc (HNSW\ncosine)", NAVY, NAVY, WHITE, "#CBD5E1", 9.0, 7.2)

    _arrow(ax, 0.165, y + h / 2, 0.195, y + h / 2)
    _arrow(ax, 0.34, y + h / 2, 0.37, y + h / 2)
    _arrow(ax, 0.535, y + h / 2, 0.565, y + h / 2)
    _arrow(ax, 0.71, y + h / 2, 0.74, y + h / 2)
    _arrow(ax, 0.855, y + h / 2, 0.88, y + h / 2)

    # Secondary branches (OCR + Registry + Reject)
    _box(ax, 0.195, 0.10, 0.145, 0.21, "Reject Clearly", "Unsupported / empty\nEncrypted / duplicate", ROSE_BG, ROSE, ROSE)
    _arrow(ax, 0.267, y, 0.267, 0.31, ROSE, "error", (0.045, 0.0))

    _box(ax, 0.37, 0.10, 0.165, 0.21, "Tesseract OCR", "Scanned PDF pages\nImages & image slides\nGrayscale + autocontrast", AMBER_BG, AMBER)
    _arrow(ax, 0.43, y, 0.43, 0.31, AMBER, "low text", (-0.052, 0.0))
    _arrow(ax, 0.48, 0.31, 0.48, y, TEAL, "OCR text", (0.052, 0.0))

    _box(ax, 0.74, 0.10, 0.245, 0.21, "JSON Registry & Metadata", "doc_id, file_hash, chunk_count,\npage/slide/sheet, language, OCR flag", BG_LIGHT, SLATE)
    _arrow(ax, 0.93, y, 0.93, 0.31, SLATE, "sync", (0.036, 0.0))

    # Footer bar
    ax.text(0.5, 0.03, "Batch upsert (100 chunks/batch) · Unicode NFC normalization · Language heuristic warning for non-English files",
            ha="center", va="center", fontsize=7.6, color=MUTED, style="italic")

    fig.savefig(OUT_DIR / "ingestion_pipeline.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def draw_query_pipeline() -> None:
    fig, ax = _new_canvas(
        11.4, 5.1,
        "DocuMind AI — Query, Retrieval & Strict Grounding Pipeline",
        "Dual-path architecture routing full-document summaries to Map-Reduce and factual questions to Hybrid RAG",
    )

    # Entry node
    _box(ax, 0.02, 0.42, 0.13, 0.22, "User Query", "+ Search scope\n(1 doc or all)\n+ Chat history", INDIGO_BG, INDIGO)
    _box(ax, 0.18, 0.42, 0.13, 0.22, "Intent Router", "is_summary_query()\nRegex & phrase\nclassifier", AMBER_BG, AMBER)
    _arrow(ax, 0.15, 0.53, 0.18, 0.53)

    # Top path: Map-Reduce Summary
    _box(ax, 0.36, 0.65, 0.22, 0.18, "Fetch ALL Chunks", "Bypass top-k retrieval\nGroup into ~6k-char batches", TEAL_BG, TEAL)
    _box(ax, 0.62, 0.65, 0.17, 0.18, "Map-Reduce LLM", "Map batch summaries\nRecursive Reduce", GREEN_BG, GREEN)
    _box(ax, 0.83, 0.65, 0.15, 0.18, "Structured Summary", "Overview + Key Points\n+ Source locations", NAVY, NAVY, WHITE, "#CBD5E1", 9.0, 7.2)

    _arrow(ax, 0.245, 0.64, 0.36, 0.74, TEAL, "summary", (-0.01, 0.04))
    _arrow(ax, 0.58, 0.74, 0.62, 0.74, TEAL)
    _arrow(ax, 0.79, 0.74, 0.83, 0.74, GREEN)

    # Bottom path: Q&A RAG
    _box(ax, 0.34, 0.27, 0.125, 0.22, "Query Rewriter", "Resolve pronouns\nusing chat history\n(temp = 0.0)", INDIGO_BG, INDIGO)
    _box(ax, 0.495, 0.27, 0.15, 0.22, "Hybrid Retrieval", "Dense Cosine + BM25\nRRF (k=60) +\nOptional Reranker", TEAL_BG, TEAL)
    _box(ax, 0.675, 0.27, 0.12, 0.22, "Threshold Gate", "max_vec >= 0.35?\nStrict grounding\ncheck", AMBER_BG, AMBER)
    _box(ax, 0.835, 0.31, 0.145, 0.21, "Grounded LLM", "XML <context> data\ntemp 0.0–0.2\n+ [Source N]", GREEN_BG, GREEN)

    _arrow(ax, 0.245, 0.42, 0.34, 0.38, INDIGO, "Q&A", (-0.01, -0.04))
    _arrow(ax, 0.465, 0.38, 0.495, 0.38)
    _arrow(ax, 0.645, 0.38, 0.675, 0.38)
    _arrow(ax, 0.795, 0.40, 0.835, 0.415, GREEN, "pass", (0, 0.045))

    # Refusal path
    _box(ax, 0.675, 0.06, 0.305, 0.14, "Exact Grounded Refusal (Zero LLM Call)",
         '"This information is not available in the uploaded document."', ROSE_BG, ROSE, ROSE, ROSE, 8.6, 7.2)
    _arrow(ax, 0.735, 0.27, 0.735, 0.20, ROSE, "fail", (-0.032, 0.0))

    # Prompt injection shield annotation
    ax.text(0.907, 0.255, "Prompt injection defense:\n<context> = untrusted DATA", ha="center", va="center",
            fontsize=6.8, color=SLATE, bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_LIGHT, edgecolor=BORDER))

    fig.savefig(OUT_DIR / "query_pipeline.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def draw_hybrid_rrf() -> None:
    fig, ax = _new_canvas(
        10.4, 4.1,
        "How Hybrid Search + Reciprocal Rank Fusion (RRF) Works",
        "Combining semantic meaning (Dense Vectors) with exact keyword matching (BM25) on a shared rank scale",
    )

    _box(ax, 0.02, 0.39, 0.16, 0.24, "Standalone\nQuery", '"What is SLA\nfor SEV-1?"', INDIGO_BG, INDIGO)

    _box(ax, 0.24, 0.56, 0.22, 0.22, "Dense Vector Search", "ChromaDB HNSW (Cosine)\nFinds paraphrases &\nconceptual matches", TEAL_BG, TEAL)
    _box(ax, 0.24, 0.20, 0.22, 0.22, "BM25 Keyword Search", "BM25Okapi (IDF + TF)\nNails exact codes like\n'SEV-1', 'CS-2026-4419'", AMBER_BG, AMBER)

    _box(ax, 0.53, 0.36, 0.21, 0.30, "RRF Fusion (k = 60)", "score(d) = Σ 1 / (60 + rank)\nRank-only formula avoids\nscore-scale mismatch", INDIGO_BG, INDIGO)
    _box(ax, 0.79, 0.52, 0.19, 0.24, "Semantic Gate", "Check max cosine ≥ 0.35\nBlocks false positives\nfrom rank-only scores", ROSE_BG, ROSE)
    _box(ax, 0.79, 0.18, 0.19, 0.24, "Top-K / Rerank", "Optional Cross-Encoder\nre-scores (q, chunk)\njointly → top 5", GREEN_BG, GREEN)

    _arrow(ax, 0.18, 0.55, 0.24, 0.67, TEAL)
    _arrow(ax, 0.18, 0.46, 0.24, 0.31, AMBER)
    _arrow(ax, 0.46, 0.67, 0.53, 0.56, TEAL, "top 15", (0, 0.04))
    _arrow(ax, 0.46, 0.31, 0.53, 0.45, AMBER, "top 15", (0, -0.04))
    _arrow(ax, 0.74, 0.56, 0.79, 0.64, ROSE)
    _arrow(ax, 0.885, 0.52, 0.885, 0.42, GREEN, "pass", (0.04, 0.0))

    ax.text(0.5, 0.05, "Example: Chunk in Dense #2 and BM25 #1 gets 1/62 + 1/61 = 0.0325 — beating a chunk ranked #1 in only one list (1/61 = 0.0164).",
            ha="center", va="center", fontsize=7.8, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_LIGHT, edgecolor=BORDER))

    fig.savefig(OUT_DIR / "hybrid_rrf_diagram.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def draw_chunk_overlap() -> None:
    fig, ax = _new_canvas(
        10.0, 3.1,
        "Recursive Chunking with Sliding Overlap",
        "Default chunk_size = 800 characters · chunk_overlap = 150 characters (prevents losing boundary facts)",
    )

    # Full document bar
    ax.add_patch(FancyBboxPatch((0.05, 0.64), 0.90, 0.13, boxstyle="round,pad=0.005,rounding_size=0.015",
                                facecolor=BG_LIGHT, edgecolor=SLATE, lw=1.2))
    ax.text(0.50, 0.705, "Original Document Segment (e.g., PDF Page 2, 1,900 chars)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    # Fact straddling boundary
    ax.add_patch(FancyBboxPatch((0.36, 0.655), 0.10, 0.10, boxstyle="round,pad=0.002,rounding_size=0.01",
                                facecolor="#FDE68A", edgecolor=AMBER, lw=1.2, zorder=4))
    ax.text(0.41, 0.705, "Key Fact", ha="center", va="center", fontsize=7.4, fontweight="bold", color=AMBER, zorder=5)

    # Chunk 1, 2, 3
    ax.add_patch(FancyBboxPatch((0.05, 0.38), 0.41, 0.14, boxstyle="round,pad=0.005,rounding_size=0.018",
                                facecolor=INDIGO_BG, edgecolor=INDIGO, lw=1.6))
    ax.text(0.22, 0.45, "Chunk 1 (800 chars)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=INDIGO)

    ax.add_patch(FancyBboxPatch((0.36, 0.20), 0.41, 0.14, boxstyle="round,pad=0.005,rounding_size=0.018",
                                facecolor=TEAL_BG, edgecolor=TEAL, lw=1.6))
    ax.text(0.58, 0.27, "Chunk 2 (800 chars)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEAL)

    ax.add_patch(FancyBboxPatch((0.67, 0.38), 0.28, 0.14, boxstyle="round,pad=0.005,rounding_size=0.018",
                                facecolor=GREEN_BG, edgecolor=GREEN, lw=1.6))
    ax.text(0.81, 0.45, "Chunk 3 (tail)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=GREEN)

    # Highlight overlap zones
    ax.add_patch(FancyBboxPatch((0.36, 0.38), 0.10, 0.14, boxstyle="square,pad=0", facecolor="#FDE68A", edgecolor=AMBER, lw=1.2, alpha=0.85, zorder=4))
    ax.add_patch(FancyBboxPatch((0.36, 0.20), 0.10, 0.14, boxstyle="square,pad=0", facecolor="#FDE68A", edgecolor=AMBER, lw=1.2, alpha=0.85, zorder=4))
    ax.text(0.41, 0.45, "150 ch\noverlap", ha="center", va="center", fontsize=6.6, fontweight="bold", color=AMBER, zorder=5)
    ax.text(0.41, 0.27, "150 ch\noverlap", ha="center", va="center", fontsize=6.6, fontweight="bold", color=AMBER, zorder=5)

    ax.add_patch(FancyBboxPatch((0.67, 0.20), 0.10, 0.14, boxstyle="square,pad=0", facecolor="#FDE68A", edgecolor=AMBER, lw=1.2, alpha=0.85, zorder=4))
    ax.text(0.72, 0.27, "150 ch\noverlap", ha="center", va="center", fontsize=6.6, fontweight="bold", color=AMBER, zorder=5)

    ax.text(0.50, 0.07, "Separator priority:  \\n\\n (paragraphs)  →  \\n (lines)  →  '. ' / '! ' / '? ' (sentences)  →  '; ' / ', '  →  ' '  →  character fallback",
            ha="center", va="center", fontsize=7.8, color=SLATE)

    fig.savefig(OUT_DIR / "chunk_overlap_diagram.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def draw_map_reduce() -> None:
    fig, ax = _new_canvas(
        10.2, 4.0,
        "Map-Reduce Summarization vs. Top-K Retrieval",
        "Why summarizing a full document requires processing every chunk — not just 5 chunks matching the word 'summary'",
    )

    # Top row: Map-Reduce batches
    batch_xs = [0.04, 0.22, 0.40, 0.58]
    for i, bx in enumerate(batch_xs, start=1):
        _box(ax, bx, 0.58, 0.14, 0.18, f"Batch {i}", "Chunks ≤ 6k chars", INDIGO_BG, INDIGO, title_size=8.6, sub_size=7.0)
        _box(ax, bx, 0.30, 0.14, 0.17, f"Summary {i}", "MAP LLM call", TEAL_BG, TEAL, title_size=8.4, sub_size=7.0)
        _arrow(ax, bx + 0.07, 0.58, bx + 0.07, 0.47, INDIGO)
        _arrow(ax, bx + 0.07, 0.30, 0.825, 0.21, TEAL)

    # Reduce box
    _box(ax, 0.76, 0.14, 0.21, 0.24, "REDUCE Step", "Combines ALL summaries\n(recursive if > 6k chars)\n→ Overview + Key Points", GREEN_BG, GREEN, title_size=9.2, sub_size=7.2)

    # Contrast callout
    _box(ax, 0.04, 0.06, 0.66, 0.14, "Why Top-K RAG Fails Here",
         "A 50-page PDF has ~180 chunks. Top-K (k=5) reads only ~2.7% of the file, missing entire chapters!",
         ROSE_BG, ROSE, ROSE, SLATE, 8.6, 7.2)

    fig.savefig(OUT_DIR / "map_reduce_diagram.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def draw_rag_vs_alternatives() -> None:
    fig, ax = _new_canvas(
        10.0, 3.6,
        "RAG vs. Fine-Tuning vs. Long-Context Prompting",
        "Decision lens used in technical interviews (1 = Low / Weak, 5 = High / Strong)",
    )
    plt.close(fig)

    # Clean grouped bar chart
    categories = ["Fresh Data\nUpdates", "Source\nCitations", "Low Halluc.\nControl", "Low Cost\nPer Query", "Tone/Style\nAdaptation"]
    rag = [5, 5, 5, 4, 2]
    finetune = [1, 1, 2, 5, 5]
    long_ctx = [5, 3, 3, 1, 2]

    import numpy as np
    x = np.arange(len(categories))
    w = 0.24

    fig, ax = plt.subplots(figsize=(9.6, 3.7), dpi=220)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(BG_LIGHT)
    ax.bar(x - w, rag, w, label="RAG (DocuMind AI)", color=INDIGO, edgecolor=WHITE)
    ax.bar(x, long_ctx, w, label="Long-Context Prompt", color=TEAL, edgecolor=WHITE)
    ax.bar(x + w, finetune, w, label="Fine-Tuning", color=AMBER, edgecolor=WHITE)

    ax.set_ylim(0, 5.8)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.8, color=NAVY, fontweight="bold")
    ax.set_ylabel("Capability Score (1–5)", fontsize=8.8, color=SLATE)
    ax.set_title("RAG vs. Long-Context Prompting vs. Fine-Tuning", fontsize=12.5, fontweight="bold", color=NAVY, pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color=BORDER)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=True, facecolor=WHITE, edgecolor=BORDER, ncol=3, loc="upper center", fontsize=8.4)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "rag_vs_alternatives.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    draw_ingestion_pipeline()
    draw_query_pipeline()
    draw_hybrid_rrf()
    draw_chunk_overlap()
    draw_map_reduce()
    draw_rag_vs_alternatives()
    print(f"Generated diagrams in {OUT_DIR}:")
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
