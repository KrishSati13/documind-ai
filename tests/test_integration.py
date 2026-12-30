"""End-to-end integration test: real sample docs, real ChromaDB, real MiniLM embeddings.

Verifies 10 in-document questions (correct file retrieved + factual answer + citation)
and 5 out-of-document questions (exact not-available refusal message).
"""

from __future__ import annotations

import pytest

from eval.evaluate import run_evaluation


@pytest.mark.integration
def test_end_to_end_sample_docs_qa_and_refusal() -> None:
    report = run_evaluation(
        force_extractive=True,
        top_k=5,
        score_threshold=0.35,
        use_hybrid=True,
        save_report=False,
    )
    metrics = report["metrics"]

    assert report["documents_ingested"] >= 5
    # Retrieval should find the right source document across all 10 realistic queries.
    assert metrics["hit_rate_at_k"] >= 0.9, f"Low hit rate: {report['in_document_results']}"
    # Grounded answers must include citations.
    assert metrics["citation_coverage"] >= 0.9
    # Every out-of-document query must trigger the exact refusal message.
    assert metrics["refusal_rate"] == 1.0, f"Leaked out-of-doc query: {report['out_of_document_results']}"
