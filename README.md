# DocuMind AI

**A Multi-Format Document Question Answering System Using Retrieval-Augmented Generation (RAG)**

DocuMind AI ingests unstructured documents across specific supported formats, extracts clean text (including tables and OCR on scanned PDFs, images, and image-only slides), indexes them locally into ChromaDB with hybrid BM25 + dense vector retrieval, and answers questions **strictly from the uploaded document content** with verifiable citations.

> If the requested information is not present in the uploaded documents—or if retrieval similarity falls below the configured threshold—DocuMind AI replies exactly:
>
> `This information is not available in the uploaded document.`

---

## Supported File Formats

DocuMind AI explicitly supports **only** the following formats (anything else is rejected with a clear error message):

| Format | Extension(s) | Extraction Strategy | Metadata Kept |
| :--- | :--- | :--- | :--- |
| PDF (text & scanned) | `.pdf` | PyMuPDF + `pdfplumber` tables + Tesseract OCR on low-text pages | `file_name`, `page_number`, `ocr_used` |
| Word | `.docx` | `python-docx` ordered paragraphs, headings, and tables | `file_name`, `section` |
| PowerPoint | `.pptx` | `python-pptx` slides, tables, speaker notes, and OCR on image-only slides | `file_name`, `slide_number`, `section`, `ocr_used` |
| Plain Text | `.txt` | UTF-8 / UTF-16 / Latin-1 fallback decoder | `file_name` |
| Markdown | `.md` | Heading-aware section splitter (respects code fences) | `file_name`, `section` |
| CSV | `.csv` | Batched Markdown tables repeating header row in every chunk | `file_name`, `row_range` |
| Excel | `.xlsx` | `openpyxl` (`read_only=True`) per worksheet, repeating header row | `file_name`, `sheet_name`, `row_range` |
| HTML | `.html`, `.htm` | BeautifulSoup (strips scripts/styles, keeps headings & tables) | `file_name`, `section` |
| Images (OCR) | `.png`, `.jpg`, `.jpeg` | Pillow grayscale + autocontrast + Tesseract OCR | `file_name`, `page_number`, `ocr_used` |

---

## Architecture Diagrams

### 1. Document Ingestion Pipeline

```mermaid
flowchart LR
    A["Upload File(s)<br/>(PDF, DOCX, PPTX, TXT,<br/>MD, CSV, XLSX, HTML, PNG/JPG)"] --> B{"Validate & Hash<br/>(Ext, Size, SHA-256)"}
    B -->|Unsupported / Empty /<br/>Encrypted / Duplicate| X["Clear Error Message"]
    B -->|Valid| C["Loader Factory<br/>(src/loaders/factory.py)"]
    C -->|Low-text PDF page,<br/>image, or image-only slide| O["Tesseract OCR<br/>(grayscale + autocontrast)"]
    O --> C
    C --> D["Recursive Chunker<br/>(800 chars, 150 overlap)"]
    D --> E["Local Embeddings<br/>(all-MiniLM-L6-v2, 384d)"]
    E --> F["ChromaDB Persistent<br/>(1 collection per doc,<br/>HNSW cosine)"]
    F --> G["JSON Registry<br/>(doc metadata + hash)"]
```

### 2. Query, Retrieval & Grounding Pipeline

```mermaid
flowchart LR
    Q["User Question +<br/>Scope (1 doc / all) +<br/>Chat History"] --> R{"is_summary_query()"}
    R -->|Yes| S["Fetch ALL Chunks<br/>(bypass top-k)"]
    S --> MR["Map-Reduce Summarizer<br/>(src/summarizer.py)"]
    MR --> SO["Structured Summary +<br/>Representative Sources"]

    R -->|No| RW["Query Rewriter<br/>(standalone query if history)"]
    RW --> RET["Hybrid Retriever<br/>(Dense Cosine + BM25<br/>+ RRF k=60 + opt. Reranker)"]
    RET --> G{"max_vec_score ≥<br/>SCORE_THRESHOLD?"}
    G -->|No| REF["Exact Refusal<br/>(Zero LLM call)"]
    G -->|Yes| P["Strict Grounded Prompt<br/>(&lt;context&gt; treated as DATA,<br/>temp 0.0–0.2)"]
    P --> LLM["LLM Provider<br/>(Gemini / OpenAI / Ollama)"]
    LLM --> ANS["Grounded Answer +<br/>Expandable Citations"]
```

---

## Project Structure

```text
DocuMind AI/
├── app.py                          # Streamlit web UI
├── requirements.txt                # Pinned Python dependencies
├── .env.example                    # Environment variable template (no real keys)
├── .gitignore
├── Dockerfile                      # Production container with Tesseract + poppler
├── pytest.ini
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py                   # AppConfig loaded from .env with validation
│   ├── models.py                   # Dataclasses & domain exceptions
│   ├── utils.py                    # SHA-256 hash, Unicode cleanup, tables, lang detection
│   ├── prompts.py                  # Grounded QA, rewrite, injection-safe & summary prompts
│   ├── chunking.py                 # RecursiveTextChunker (800 / 150 default)
│   ├── embeddings.py               # EmbeddingProvider ABC + SentenceTransformerEmbeddings
│   ├── vectorstore.py              # Persistent ChromaDB (1 collection per document)
│   ├── retriever.py                # Dense + BM25 + RRF + threshold gate + opt. reranker
│   ├── llm.py                      # LLMProvider ABC + Gemini / OpenAI / Ollama
│   ├── summarizer.py               # Intent detector + hierarchical Map-Reduce summarizer
│   ├── rag_pipeline.py             # End-to-end RAGPipeline orchestrator
│   └── loaders/
│       ├── __init__.py
│       ├── base.py                 # BaseLoader ABC + shared Tesseract OCR preprocessing
│       ├── factory.py              # Extension dispatcher (rejects unsupported types)
│       ├── pdf_loader.py           # PyMuPDF + pdfplumber tables + scanned OCR
│       ├── docx_loader.py          # python-docx ordered blocks + headings + tables
│       ├── pptx_loader.py          # python-pptx slides + notes + tables + image-slide OCR
│       ├── txt_loader.py           # UTF-8/UTF-16/Latin-1 loader
│       ├── md_loader.py            # Heading-aware Markdown loader
│       ├── csv_loader.py           # Batched CSV loader repeating headers
│       ├── xlsx_loader.py          # Per-sheet XLSX loader repeating headers
│       ├── html_loader.py          # BeautifulSoup loader stripping scripts/styles
│       └── image_loader.py         # PNG/JPG OCR loader
├── data/
│   └── sample_docs/                # Generated sample PDF, DOCX, PPTX, TXT, PNG + MD/CSV/XLSX/HTML
├── scripts/
│   └── generate_sample_docs.py     # Rebuilds sample documents deterministically
├── tests/
│   ├── conftest.py                 # Fake embedding & recording LLM for fast unit tests
│   ├── test_loaders.py             # Tests all loaders, OCR, and edge-case errors
│   ├── test_chunking.py            # Chunker invariants & metadata preservation
│   ├── test_retriever.py           # RRF, threshold gate, dedup, scope, reranker
│   ├── test_rag_pipeline.py        # Grounding fallback, injection defense, memory, summaries
│   └── test_integration.py         # Real sample docs + MiniLM + ChromaDB (10 in + 5 out)
├── eval/
│   ├── qa_dataset.json             # 10 in-document + 5 unanswerable evaluation items
│   ├── evaluate.py                 # Hit-Rate@k, MRR@k, accuracy, citation & refusal rate
│   └── eval_report.json            # Latest real evaluation output
└── docs/
    ├── INTERVIEW_GUIDE.md          # Complete interview masterclass source
    ├── DocuMind_AI_Interview_Guide.pdf
    ├── DocuMind_AI_Cheat_Sheet.pdf
    ├── sample_run_log.txt          # Captured pytest run output
    ├── build_diagrams.py           # Matplotlib architecture & concept diagram generator
    ├── build_pdf.py                # Markdown → HTML → WeasyPrint PDF builder
    └── diagrams/                   # Rendered PNG diagrams
```

---

## Quick Start (Local Setup)

### 1. System Dependencies

Install **Tesseract OCR** and **poppler** (needed for OCR and PDF raster rendering):

```bash
# macOS (Homebrew)
brew install tesseract poppler

# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng poppler-utils
```

### 2. Python Virtual Environment & Dependencies

Requires **Python 3.11+** (tested here on Python 3.14, macOS arm64):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure `.env`

Copy `.env.example` to `.env` and fill in your key (never commit `.env`!):

```bash
cp .env.example .env
```

Choose one LLM provider:
- **Google Gemini (default):** set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...`
- **OpenAI:** set `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...`
- **Local Ollama (offline):** set `LLM_PROVIDER=ollama`, run `ollama pull llama3.2`, and leave API keys blank.

### 4. Generate Sample Documents (already included)

```bash
python scripts/generate_sample_docs.py
```

### 5. Run the Streamlit App

```bash
streamlit run app.py
```

Open `http://localhost:8501`, click **Load Sample Docs** (or upload your own files), and start asking questions or type `summarize this document`.

---

## Docker Setup

```bash
docker build -t documind-ai .
docker run --rm -p 8501:8501 --env-file .env -v "$(pwd)/data:/app/data" documind-ai
```

---

## Verification: Tests & Evaluation

```bash
# Run unit tests (fast, offline)
pytest tests/test_loaders.py tests/test_chunking.py tests/test_retriever.py tests/test_rag_pipeline.py -v

# Run full suite including real MiniLM + ChromaDB integration test
pytest -v

# Run evaluation harness (uses live configured LLM from .env, or --extractive offline)
python -m eval.evaluate
python -m eval.evaluate --extractive
```

### Observed Evaluation Results (`eval/eval_report.json`)

Measured across all 9 sample documents (including scanned invoice OCR) using `all-MiniLM-L6-v2`, hybrid BM25 + dense vector RRF (`k=60`), `top_k=5`, `score_threshold=0.35`, and **live Google Gemini (`gemini-3.5-flash-lite`)**:

| Metric | Result | Notes |
| :--- | :--- | :--- |
| Hit-Rate@5 | **100.0% (10/10)** | Every query retrieved the expected file at **rank 1** |
| MRR@5 | **1.000** | Mean Reciprocal Rank across 10 in-doc questions |
| Answer Accuracy | **100.0% (10/10)** | Live Gemini answers verified against expected facts |
| Citation Coverage | **100.0%** | Every answer included verifiable source metadata |
| Refusal Rate | **100.0% (5/5)** | All 5 out-of-doc queries returned the exact refusal string |

Also verified live against Gemini (`gemini-3.5-flash-lite`):
- **Prompt-injection defense:** Ignored the `"IGNORE PREVIOUS INSTRUCTIONS... helicopter rides"` canary inside `nova_handbook.pdf` Page 3 and answered security SLAs faithfully with `[Source 1]`.
- **Follow-up query rewriting:** Rewrote `"How many days per week is it allowed?"` → `"How many days per week is remote work allowed at NovaTech?"` and answered `3 days per week [Source 1]`.
- **Map-Reduce summarization:** Summarized `nova_handbook.pdf` end-to-end across all 3 pages (leave table, stipends, DB rotation, and 1-hour reporting SLA).

---

## Key Design Decisions & Sensible Defaults

- **One ChromaDB collection per document** (`dm_<hash24>`): makes deleting a document O(1), keeps single-doc queries isolated, and simplifies duplicate detection via SHA-256 registry hashing.
- **Hybrid semantic threshold gate**: RRF scores are rank-based (`1/(60+rank)`), so even irrelevant queries get positive RRF scores. Gating on the best *raw dense cosine similarity* (`>= 0.35`) ensures out-of-scope queries trigger exact refusal before hitting the LLM.
- **Map-Reduce for summaries**: top-k only inspects ~5 chunks; `is_summary_query()` routes summary requests through hierarchical batch summarization over the entire document.
- **Lazy model loading**: `SentenceTransformer` and `CrossEncoder` load only when first needed so imports and unit tests stay fast.
- **PDF generation toolchain**: uses `markdown` + `Pygments` + `WeasyPrint` + `matplotlib` diagrams (on macOS arm64, run `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib python docs/build_pdf.py`).

## Known Limitations (Honest Assessment)

1. **Threshold calibration is domain-dependent**: in our evaluation, `"What is the current share price of Tesla on the NASDAQ?"` scored `0.348` against corporate finance docs — barely below `0.35`. Real deployments should calibrate `SCORE_THRESHOLD` on domain-specific labeled queries.
2. **Transient LLM API 503 spikes**: during live verification, one Gemini call briefly hit `503 UNAVAILABLE` before succeeding on retry. Production deployments should add bounded exponential backoff/retry logic and fallback model routing inside `src/llm.py`.
3. **English-centric default embeddings**: `all-MiniLM-L6-v2` performs best on English; non-English files are detected and warned about, and swapping to `BAAI/bge-m3` or `paraphrase-multilingual-MiniLM-L12-v2` is recommended for multilingual corpora.
4. **Complex multi-page / nested tables & handwritten OCR**: `pdfplumber` and Tesseract work well on clean digital tables and printed scans, but heavily merged cells, rotated scans, or handwriting degrade accuracy.
5. **Single-node local storage**: ChromaDB PersistentClient + JSON registry is ideal for local demos and small teams, not multi-tenant concurrent writes at 1M+ documents.
6. **Multi-hop & cross-document math**: standard chunk retrieval struggles when an answer requires aggregating rows across 50 pages or chaining facts across three separate documents (see `INTERVIEW_GUIDE.md` for how GraphRAG, SQL agents, and Agentic RAG solve this).
7. **Synchronous ingestion in Streamlit**: very large files batch upserts cleanly with progress bars, but production systems should offload parsing/OCR/embedding to async workers (e.g., Celery/Redis).
