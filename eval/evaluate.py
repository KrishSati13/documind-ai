"""Evaluation harness reporting Hit-Rate@k, MRR@k, fact correctness, and refusal rate.

Usage:
    python -m eval.evaluate                 # Uses configured LLM provider if API key is set,
                                            # else runs real retrieval + extractive baseline
    python -m eval.evaluate --extractive    # Force extractive baseline (zero API calls)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT, SUPPORTED_EXTENSIONS, AppConfig
from src.llm import LLMProvider, create_llm_provider
from src.models import ConfigurationError
from src.prompts import NOT_AVAILABLE_MESSAGE
from src.rag_pipeline import RAGPipeline

DATASET_PATH = PROJECT_ROOT / "eval" / "qa_dataset.json"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_docs"
REPORT_PATH = PROJECT_ROOT / "eval" / "eval_report.json"


class ExtractiveBaselineLLM(LLMProvider):
    """Deterministic zero-API-cost baseline that extracts matching sentences from context.

    Used ONLY by offline evaluation when no Gemini/OpenAI/Ollama endpoint is available,
    so retrieval, citation, and refusal metrics are still verified honestly end to end.
    """

    @property
    def provider_name(self) -> str:
        return "extractive-baseline"

    @property
    def model_name(self) -> str:
        return "sentence-overlap-v1"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        ctx_match = re.search(r"<context>(.*?)</context>", user_prompt, re.DOTALL)
        q_match = re.search(r"<question>(.*?)</question>", user_prompt, re.DOTALL)
        if not ctx_match or not q_match:
            return NOT_AVAILABLE_MESSAGE

        context = ctx_match.group(1)
        question = q_match.group(1).lower()
        q_tokens = set(re.findall(r"[a-z0-9]+", question)) - {
            "the", "is", "are", "was", "were", "a", "an", "in", "of", "to", "for", "on", "what", "how", "who", "many", "much", "does", "did", "can"
        }

        sources = re.split(r"\n---\n", context)
        best_lines: list[tuple[int, str, str]] = []
        for src in sources:
            header_match = re.search(r"\[(Source \d+)\]", src)
            label = header_match.group(1) if header_match else "Source 1"
            body = re.sub(r"^\[Source \d+\].*?\n", "", src.strip())
            for line in re.split(r"(?<=[.!?])\s+|\n+", body):
                line = line.strip()
                if not line:
                    continue
                l_tokens = set(re.findall(r"[a-z0-9]+", line.lower()))
                overlap = len(q_tokens & l_tokens)
                if overlap > 0:
                    best_lines.append((overlap, label, line))

        if not best_lines:
            return NOT_AVAILABLE_MESSAGE

        best_lines.sort(key=lambda x: x[0], reverse=True)
        top = best_lines[:3]
        return " ".join(f"{line} [{label}]" for _, label, line in top)


def _normalize_for_match(text: str) -> str:
    return re.sub(r"[,\s$]+", "", text.lower())


def run_evaluation(
    *,
    force_extractive: bool = False,
    top_k: int = 5,
    score_threshold: float = 0.35,
    use_hybrid: bool = True,
    save_report: bool = True,
) -> dict:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    in_doc = dataset["in_document"]
    out_doc = dataset["out_of_document"]

    with tempfile.TemporaryDirectory() as tmp:
        cfg = AppConfig(
            chroma_persist_dir=Path(tmp) / "chroma",
            registry_path=Path(tmp) / "registry.json",
            top_k=top_k,
            score_threshold=score_threshold,
            use_hybrid_search=use_hybrid,
        )

        llm_mode = "live"
        if force_extractive:
            llm: LLMProvider = ExtractiveBaselineLLM()
            llm_mode = "extractive-baseline"
        else:
            try:
                llm = create_llm_provider(cfg)
            except ConfigurationError:
                llm = ExtractiveBaselineLLM()
                llm_mode = "extractive-baseline (no API key configured)"

        pipeline = RAGPipeline(cfg, llm=llm)

        sample_files = sorted(
            p for p in SAMPLE_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        ingested = []
        for path in sample_files:
            rec = pipeline.ingest_file(path)
            ingested.append({"file": rec.file_name, "chunks": rec.chunk_count, "ocr_pages": rec.ocr_pages})

        # Evaluate in-document questions.
        hits_at_k = 0
        mrr_total = 0.0
        correct_answers = 0
        cited_count = 0
        in_doc_results = []

        for item in in_doc:
            resp = pipeline.answer(item["question"], top_k=top_k, score_threshold=score_threshold)
            cited_files = [c.file_name for c in resp.citations]
            hit = item["expected_file"] in cited_files
            rank = (cited_files.index(item["expected_file"]) + 1) if hit else None
            if hit:
                hits_at_k += 1
                mrr_total += 1.0 / rank

            norm_ans = _normalize_for_match(resp.answer)
            # Check facts inside answer (and also record if facts appeared in retrieved context).
            facts_found = [
                f for f in item["expected_facts"]
                if _normalize_for_match(f) in norm_ans
            ]
            answer_correct = (not resp.refused) and (len(facts_found) == len(item["expected_facts"]))
            if answer_correct:
                correct_answers += 1
            if resp.citations:
                cited_count += 1

            in_doc_results.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "expected_file": item["expected_file"],
                    "retrieved_files": cited_files,
                    "hit_at_k": hit,
                    "rank": rank,
                    "max_vector_score": resp.max_vector_score,
                    "answer_correct": answer_correct,
                    "refused": resp.refused,
                    "cited": bool(resp.citations),
                    "answer_preview": resp.answer[:220],
                }
            )

        # Evaluate out-of-document questions (strict refusal rate).
        refusals = 0
        out_doc_results = []
        for item in out_doc:
            resp = pipeline.answer(item["question"], top_k=top_k, score_threshold=score_threshold)
            exact_refusal = resp.answer.strip() == NOT_AVAILABLE_MESSAGE
            if exact_refusal:
                refusals += 1
            out_doc_results.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "exact_refusal": exact_refusal,
                    "max_vector_score": resp.max_vector_score,
                    "answer": resp.answer,
                }
            )

        n_in = len(in_doc)
        n_out = len(out_doc)
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "embedding_model": cfg.embedding_model,
            "llm_provider": llm.provider_name,
            "llm_mode": llm_mode,
            "top_k": top_k,
            "score_threshold": score_threshold,
            "use_hybrid_search": use_hybrid,
            "documents_ingested": len(ingested),
            "metrics": {
                "hit_rate_at_k": round(hits_at_k / n_in, 4),
                "mrr_at_k": round(mrr_total / n_in, 4),
                "answer_correctness": round(correct_answers / n_in, 4),
                "citation_coverage": round(cited_count / n_in, 4),
                "refusal_rate": round(refusals / n_out, 4),
                "hits_at_k": f"{hits_at_k}/{n_in}",
                "correct_answers": f"{correct_answers}/{n_in}",
                "exact_refusals": f"{refusals}/{n_out}",
            },
            "ingested": ingested,
            "in_document_results": in_doc_results,
            "out_of_document_results": out_doc_results,
        }
        if save_report:
            REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def print_summary(report: dict) -> None:
    m = report["metrics"]
    print("\n=== DocuMind AI Evaluation Report ===")
    print(f"Embedding Model : {report['embedding_model']}")
    print(f"LLM Mode        : {report['llm_mode']} ({report['llm_provider']})")
    print(f"Hybrid Search   : {report['use_hybrid_search']} | Top-K: {report['top_k']} | Threshold: {report['score_threshold']}")
    print(f"Docs Ingested   : {report['documents_ingested']}")
    print("-" * 40)
    print(f"Hit-Rate@{report['top_k']}      : {m['hit_rate_at_k']*100:.1f}% ({m['hits_at_k']})")
    print(f"MRR@{report['top_k']}           : {m['mrr_at_k']:.3f}")
    print(f"Answer Accuracy : {m['answer_correctness']*100:.1f}% ({m['correct_answers']})")
    print(f"Citation Rate   : {m['citation_coverage']*100:.1f}%")
    print(f"Refusal Rate    : {m['refusal_rate']*100:.1f}% ({m['exact_refusals']})")
    print("-" * 40)
    print("In-Document Details:")
    for r in report["in_document_results"]:
        status = "PASS" if (r["hit_at_k"] and r["answer_correct"]) else ("HIT" if r["hit_at_k"] else "MISS")
        print(f"  [{status}] {r['id']} (rank={r['rank']}, sim={r['max_vector_score']:.3f}) -> expected {r['expected_file']}")
    print("Out-of-Document Details:")
    for r in report["out_of_document_results"]:
        status = "REFUSED" if r["exact_refusal"] else "LEAKED"
        print(f"  [{status}] {r['id']} (sim={r['max_vector_score']:.3f}) -> {r['question']}")
    print(f"\nSaved JSON report to: {REPORT_PATH}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate DocuMind AI retrieval and grounding.")
    parser.add_argument("--extractive", action="store_true", help="Force offline extractive baseline LLM")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--no-hybrid", action="store_true")
    args = parser.parse_args()

    report = run_evaluation(
        force_extractive=args.extractive,
        top_k=args.top_k,
        score_threshold=args.threshold,
        use_hybrid=not args.no_hybrid,
    )
    print_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
