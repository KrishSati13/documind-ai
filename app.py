"""DocuMind AI — Streamlit web interface for multi-format grounded RAG Q&A."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from src.config import PROJECT_ROOT, SUPPORTED_EXTENSIONS, AppConfig
from src.llm import create_llm_provider
from src.models import (
    ConfigurationError,
    DocuMindError,
    DuplicateDocumentError,
    LLMProviderError,
)
from src.prompts import NOT_AVAILABLE_MESSAGE
from src.rag_pipeline import RAGPipeline
from src.utils import setup_logging

setup_logging()

st.set_page_config(
    page_title="DocuMind AI — Grounded Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing DocuMind AI & loading embedding model...")
def get_pipeline(embedding_model: str) -> RAGPipeline:
    """Create and cache a single RAGPipeline instance per embedding model."""
    cfg = AppConfig()
    cfg.embedding_model = embedding_model
    return RAGPipeline(cfg)


def render_citations(citations: list[dict]) -> None:
    """Render an expandable Sources panel displaying file, location, score, and snippet."""
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", expanded=False):
        for cite in citations:
            badges = [f"Vector sim: `{cite['score']:.3f}`"]
            if cite.get("rrf_score") is not None:
                badges.append(f"RRF: `{cite['rrf_score']:.4f}`")
            if cite.get("rerank_score") is not None:
                badges.append(f"Rerank: `{cite['rerank_score']:.3f}`")
            if cite.get("ocr_used"):
                badges.append("OCR")
            badge_str = " · ".join(badges)
            st.markdown(
                f"**[Source {cite['source_index']}] {cite['file_name']}** — {cite['location']} ({badge_str})"
            )
            st.caption(cite["snippet"])


def ingest_uploaded_files(pipeline: RAGPipeline, files: list) -> None:
    """Persist uploaded files to a temp directory, ingest each one, and show progress."""
    if not files:
        return

    with tempfile.TemporaryDirectory() as tmp_dir:
        for file_obj in files:
            safe_name = Path(file_obj.name).name
            suffix = Path(safe_name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                st.error(
                    f"Unsupported file type `{suffix or '(none)'}` for **{safe_name}**. "
                    f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
                )
                continue

            dest = Path(tmp_dir) / safe_name
            dest.write_bytes(file_obj.getvalue())

            progress_bar = st.progress(0.0, text=f"Starting {safe_name}...")
            try:
                def _cb(frac: float, msg: str, _bar=progress_bar) -> None:
                    _bar.progress(min(max(frac, 0.0), 1.0), text=msg)

                record = pipeline.ingest_file(dest, progress_cb=_cb)
                progress_bar.empty()
                st.success(
                    f"Indexed **{record.file_name}** ({record.chunk_count} chunks, "
                    f"{record.page_count} page(s)/section(s)"
                    + (f", OCR on {record.ocr_pages}" if record.ocr_pages else "")
                    + ")."
                )
                for warning in record.warnings:
                    st.warning(f"{record.file_name}: {warning}")
            except DuplicateDocumentError as exc:
                progress_bar.empty()
                st.info(str(exc))
            except DocuMindError as exc:
                progress_bar.empty()
                st.error(f"Could not process **{safe_name}**: {exc}")
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Unexpected error processing **{safe_name}**: {exc}")


def ingest_sample_docs(pipeline: RAGPipeline) -> None:
    """Load all built-in sample documents from data/sample_docs/ for quick demos."""
    sample_dir = PROJECT_ROOT / "data" / "sample_docs"
    if not sample_dir.exists():
        st.warning("No sample documents directory found at `data/sample_docs/`.")
        return

    sample_files = sorted(
        p for p in sample_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not sample_files:
        st.warning("`data/sample_docs/` is empty.")
        return

    bar = st.progress(0.0, text="Loading sample documents...")
    added = 0
    skipped = 0
    for idx, path in enumerate(sample_files, start=1):
        try:
            pipeline.ingest_file(path)
            added += 1
        except DuplicateDocumentError:
            skipped += 1
        except DocuMindError as exc:
            st.error(f"Sample `{path.name}` failed: {exc}")
        bar.progress(idx / len(sample_files), text=f"Processed {path.name} ({idx}/{len(sample_files)})")
    bar.empty()
    st.success(f"Sample load complete: {added} added, {skipped} already indexed.")


def main() -> None:
    # ------------------------------------------------------------------
    # Sidebar: Settings & Document Library
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("DocuMind AI")
        st.caption("Strictly grounded multi-format RAG assistant")
        st.divider()

        st.subheader("Model & LLM Provider")
        default_cfg = AppConfig()
        provider = st.selectbox(
            "Provider",
            options=["gemini", "openai", "ollama"],
            index=["gemini", "openai", "ollama"].index(
                default_cfg.llm_provider if default_cfg.llm_provider in {"gemini", "openai", "ollama"} else "gemini"
            ),
            help="API keys are read strictly from environment / .env — never hardcoded.",
        )

        if provider == "gemini":
            model_name = st.text_input("Model", value=default_cfg.gemini_model)
            key_present = bool(os.getenv("GEMINI_API_KEY", "").strip()) and os.getenv("GEMINI_API_KEY") != "your_gemini_api_key_here"
            if not key_present:
                st.caption("⚠️ Set `GEMINI_API_KEY` in `.env` before asking questions.")
        elif provider == "openai":
            model_name = st.text_input("Model", value=default_cfg.openai_model)
            key_present = bool(os.getenv("OPENAI_API_KEY", "").strip()) and os.getenv("OPENAI_API_KEY") != "your_openai_api_key_here"
            if not key_present:
                st.caption("⚠️ Set `OPENAI_API_KEY` in `.env` before asking questions.")
        else:
            model_name = st.text_input("Model", value=default_cfg.ollama_model)
            st.caption(f"Ollama URL: `{default_cfg.ollama_base_url}`")

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=0.2,
            value=min(max(default_cfg.temperature, 0.0), 0.2),
            step=0.05,
            help="Kept low (0.0–0.2) to reduce hallucination and enforce factual grounding.",
        )

        st.divider()
        st.subheader("Chunking & Retrieval")
        embedding_model = st.text_input(
            "Embedding Model",
            value=default_cfg.embedding_model,
            help="Local sentence-transformers model (e.g., all-MiniLM-L6-v2 or BAAI/bge-small-en-v1.5).",
        )
        chunk_size = st.slider("Chunk Size (chars)", 300, 2000, default_cfg.chunk_size, 50)
        chunk_overlap = st.slider(
            "Chunk Overlap (chars)",
            0,
            min(500, chunk_size - 50),
            min(default_cfg.chunk_overlap, chunk_size - 50),
            25,
        )
        top_k = st.slider("Top-K Chunks", 1, 15, default_cfg.top_k, 1)
        score_threshold = st.slider(
            "Similarity Threshold",
            0.0,
            0.9,
            default_cfg.score_threshold,
            0.05,
            help="Minimum cosine similarity required. Queries below this return the not-available message.",
        )
        use_hybrid = st.toggle(
            "Hybrid Search (BM25 + Vector RRF)",
            value=default_cfg.use_hybrid_search,
        )
        use_reranker = st.toggle(
            "Cross-Encoder Reranker",
            value=default_cfg.use_reranker,
            help="Higher precision, slightly slower (downloads ms-marco-MiniLM-L-6-v2 on first use).",
        )

        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    # Initialize pipeline and sync live sidebar settings.
    pipeline = get_pipeline(embedding_model)
    pipeline.update_chunking(chunk_size, chunk_overlap)
    pipeline.config.top_k = top_k
    pipeline.config.score_threshold = score_threshold
    pipeline.config.use_hybrid_search = use_hybrid
    pipeline.config.use_reranker = use_reranker
    pipeline.config.temperature = temperature

    provider_sig = f"{provider}:{model_name}"
    if (
        pipeline.config.llm_provider != provider
        or pipeline.config.active_model_name() != model_name
        or st.session_state.get("active_provider_sig") != provider_sig
    ):
        pipeline.config.llm_provider = provider
        if provider == "gemini":
            pipeline.config.gemini_model = model_name
        elif provider == "openai":
            pipeline.config.openai_model = model_name
        else:
            pipeline.config.ollama_model = model_name
        pipeline.set_llm(None)
        st.session_state["active_provider_sig"] = provider_sig

    # ------------------------------------------------------------------
    # Main Area: Header & Upload + Document Library
    # ------------------------------------------------------------------
    st.title("DocuMind AI")
    st.markdown(
        "Upload PDF (digital or scanned), DOCX, PPTX, TXT, MD, CSV, XLSX, HTML, or PNG/JPG images. "
        "Every answer is **strictly grounded** in the retrieved content with verifiable citations."
    )

    with st.expander("Upload & Manage Documents", expanded=not bool(pipeline.list_documents())):
        col_up, col_sample = st.columns([3, 1])
        with col_up:
            uploaded = st.file_uploader(
                "Choose one or more supported files",
                accept_multiple_files=True,
                help=f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}",
            )
            if uploaded and st.button("Process Uploaded Files", type="primary"):
                ingest_uploaded_files(pipeline, uploaded)
        with col_sample:
            st.markdown("##### Quick Demo")
            st.caption("Ingest built-in sample PDF, DOCX, PPTX, TXT, and scanned image.")
            if st.button("Load Sample Docs", use_container_width=True):
                ingest_sample_docs(pipeline)

        docs = pipeline.list_documents()
        if docs:
            st.markdown(f"#### Indexed Documents ({len(docs)})")
            for rec in docs:
                c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
                c1.markdown(f"**{rec.file_name}** (`{rec.file_type.upper()}`)")
                ocr_tag = f" · OCR: {rec.ocr_pages}" if rec.ocr_pages else ""
                c2.caption(f"{rec.page_count} unit(s) · {rec.chunk_count} chunks{ocr_tag}")
                c3.caption(f"Lang: `{rec.language}` · ID: `{rec.doc_id}`")
                if c4.button("Delete", key=f"del_{rec.doc_id}", use_container_width=True):
                    pipeline.delete_document(rec.doc_id)
                    st.toast(f"Deleted {rec.file_name}")
                    st.rerun()
        else:
            st.info("No documents indexed yet. Upload files above or click **Load Sample Docs**.")

    st.divider()

    # ------------------------------------------------------------------
    # Query Scope Selector
    # ------------------------------------------------------------------
    docs = pipeline.list_documents()
    scope_options = {"All Documents": None}
    for rec in docs:
        scope_options[f"{rec.file_name} ({rec.doc_id})"] = [rec.doc_id]

    selected_label = st.selectbox(
        "Search scope",
        options=list(scope_options.keys()),
        help="Choose 'All Documents' to search across your library, or focus on one file.",
    )
    selected_doc_ids = scope_options[selected_label]

    # ------------------------------------------------------------------
    # Chat Interface
    # ------------------------------------------------------------------
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg.get("mode") == "summary":
                st.caption("Mode: Map-Reduce Full Document Summary")
            elif msg.get("mode") == "refusal":
                st.caption("Mode: Grounded Refusal (out of scope or below threshold)")
            if msg.get("rewritten_query"):
                st.caption(f"Rewritten follow-up query: *{msg['rewritten_query']}*")
            st.markdown(msg["content"])
            if msg.get("citations"):
                render_citations(msg["citations"])

    prompt = st.chat_input("Ask a question about your documents, or type 'summarize this document'...")
    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            status_box = st.empty()
            try:
                # Ensure LLM provider validates lazily only when needed (still fail clearly).
                if provider in {"gemini", "openai", "ollama"}:
                    pipeline.set_llm(create_llm_provider(pipeline.config))

                history_for_rewrite = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state["messages"][:-1]
                ]

                def _query_cb(frac: float, msg: str) -> None:
                    status_box.info(f"{msg} ({int(frac * 100)}%)")

                with st.spinner("Searching documents and generating grounded answer..."):
                    response = pipeline.answer(
                        prompt,
                        doc_ids=selected_doc_ids,
                        chat_history=history_for_rewrite,
                        top_k=top_k,
                        score_threshold=score_threshold,
                        use_hybrid=use_hybrid,
                        use_reranker=use_reranker,
                        progress_cb=_query_cb,
                    )
                status_box.empty()

                if response.mode == "summary":
                    st.caption(
                        f"Mode: Map-Reduce Full Document Summary "
                        f"({response.retrieved_count} chunks processed)"
                    )
                elif response.mode == "refusal":
                    st.caption(
                        f"Mode: Grounded Refusal (max vector sim: `{response.max_vector_score:.3f}`)"
                    )
                if response.rewritten_query:
                    st.caption(f"Rewritten follow-up query: *{response.rewritten_query}*")

                st.markdown(response.answer)

                citation_dicts = [
                    {
                        "source_index": c.source_index,
                        "file_name": c.file_name,
                        "location": c.location,
                        "snippet": c.snippet,
                        "score": c.score,
                        "rrf_score": c.rrf_score,
                        "rerank_score": c.rerank_score,
                        "ocr_used": c.ocr_used,
                    }
                    for c in response.citations
                ]
                render_citations(citation_dicts)

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "mode": response.mode,
                        "rewritten_query": response.rewritten_query,
                        "citations": citation_dicts,
                    }
                )
            except (ConfigurationError, LLMProviderError) as exc:
                status_box.empty()
                st.error(str(exc))
            except Exception as exc:
                status_box.empty()
                st.error(f"An unexpected error occurred: {exc}")
                # Keep fallback honest without hiding details from developers.
                if not docs:
                    st.info(NOT_AVAILABLE_MESSAGE)


if __name__ == "__main__":
    main()
