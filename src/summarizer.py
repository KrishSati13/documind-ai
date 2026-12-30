"""Map-reduce document summarization path (used instead of top-k RAG for summaries)."""

from __future__ import annotations

import logging
import re
from typing import Callable

from src.llm import LLMProvider
from src.models import DocumentChunk
from src.prompts import (
    MAP_SUMMARY_SYSTEM_PROMPT,
    MAP_SUMMARY_USER_TEMPLATE,
    REDUCE_SUMMARY_SYSTEM_PROMPT,
    REDUCE_SUMMARY_USER_TEMPLATE,
)
from src.utils import format_location

logger = logging.getLogger("documind.summarizer")

ProgressCallback = Callable[[float, str], None]

_SUMMARY_PATTERNS = re.compile(
    r"\b("
    r"summarize|summarise|summary|executive summary|tldr|tl;dr|"
    r"overview of (this|the) (doc|document|file|pdf|report|deck|slides|spreadsheet)|"
    r"give me (a|the) (brief|short|full|quick)?\s*summary|"
    r"what is (this|the) (doc|document|file|pdf|report) (about|covering)|"
    r"key takeaways|main points|high[- ]level overview"
    r")\b",
    re.IGNORECASE,
)


def is_summary_query(query: str) -> bool:
    """Detect whether the user is asking for a full-document summary rather than lookup QA."""
    return bool(_SUMMARY_PATTERNS.search(query.strip()))


def _batch_chunks(chunks: list[DocumentChunk], max_batch_chars: int) -> list[str]:
    """Group ordered chunks into labeled text batches fitting within max_batch_chars."""
    batches: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for chunk in chunks:
        file_name = chunk.metadata.get("file_name", "unknown")
        loc = format_location(chunk.metadata)
        labeled = f"[{file_name} | {loc}]\n{chunk.text}"
        if current_parts and current_len + len(labeled) > max_batch_chars:
            batches.append("\n\n".join(current_parts))
            current_parts = [labeled]
            current_len = len(labeled)
        else:
            current_parts.append(labeled)
            current_len += len(labeled)

    if current_parts:
        batches.append("\n\n".join(current_parts))
    return batches


class MapReduceSummarizer:
    """Summarize entire documents faithfully using hierarchical map-reduce.

    Why not use top-k retrieval for summarization?
    Top-k only sees 5 chunks similar to the word "summarize", completely missing
    most of a multi-page document. Map-reduce processes every single chunk.
    """

    def __init__(
        self,
        llm: LLMProvider,
        *,
        batch_chars: int = 6000,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        self.llm = llm
        self.batch_chars = max(500, batch_chars)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def summarize(
        self,
        chunks: list[DocumentChunk],
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[str, dict[str, int]]:
        """Run map-reduce over all chunks and return (summary_text, stats_dict)."""
        if not chunks:
            return "", {"batches": 0, "map_calls": 0, "reduce_calls": 0}

        batches = _batch_chunks(chunks, self.batch_chars)
        map_calls = 0
        reduce_calls = 0

        # Fast path: document fits in one batch, so a single reduce-style call suffices.
        if len(batches) == 1:
            if progress_cb:
                progress_cb(0.5, "Summarizing document (single batch)...")
            summary = self.llm.generate(
                REDUCE_SUMMARY_SYSTEM_PROMPT,
                REDUCE_SUMMARY_USER_TEMPLATE.format(summaries=batches[0]),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            reduce_calls = 1
            if progress_cb:
                progress_cb(1.0, "Summary complete")
            return summary, {"batches": 1, "map_calls": 0, "reduce_calls": reduce_calls}

        # MAP phase: summarize every batch independently.
        section_summaries: list[str] = []
        total_batches = len(batches)
        for idx, batch_text in enumerate(batches, start=1):
            if progress_cb:
                progress_cb(
                    (idx / (total_batches + 1)),
                    f"Map step: summarizing batch {idx}/{total_batches}",
                )
            partial = self.llm.generate(
                MAP_SUMMARY_SYSTEM_PROMPT,
                MAP_SUMMARY_USER_TEMPLATE.format(text=batch_text),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            section_summaries.append(f"### Batch {idx}\n{partial}")
            map_calls += 1

        # REDUCE phase: recursively merge summaries if their combined length is still large.
        current_level = section_summaries
        while len("\n\n".join(current_level)) > self.batch_chars and len(current_level) > 1:
            next_level: list[str] = []
            group_buf: list[str] = []
            group_len = 0
            for item in current_level:
                if group_buf and group_len + len(item) > self.batch_chars:
                    merged = self.llm.generate(
                        MAP_SUMMARY_SYSTEM_PROMPT,
                        MAP_SUMMARY_USER_TEMPLATE.format(text="\n\n".join(group_buf)),
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    )
                    next_level.append(merged)
                    reduce_calls += 1
                    group_buf = [item]
                    group_len = len(item)
                else:
                    group_buf.append(item)
                    group_len += len(item)
            if group_buf:
                merged = self.llm.generate(
                    MAP_SUMMARY_SYSTEM_PROMPT,
                    MAP_SUMMARY_USER_TEMPLATE.format(text="\n\n".join(group_buf)),
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                next_level.append(merged)
                reduce_calls += 1
            current_level = next_level

        if progress_cb:
            progress_cb(0.95, "Reduce step: combining section summaries...")

        final_summary = self.llm.generate(
            REDUCE_SUMMARY_SYSTEM_PROMPT,
            REDUCE_SUMMARY_USER_TEMPLATE.format(summaries="\n\n".join(current_level)),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        reduce_calls += 1

        if progress_cb:
            progress_cb(1.0, "Summary complete")

        return final_summary, {
            "batches": total_batches,
            "map_calls": map_calls,
            "reduce_calls": reduce_calls,
        }
