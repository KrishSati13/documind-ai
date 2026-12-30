"""Shared test helpers and fake providers for fast, deterministic unit tests."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from src.embeddings import EmbeddingProvider
from src.llm import LLMProvider


class FakeEmbeddingProvider(EmbeddingProvider):
    """Lightweight bag-of-words hashed embedding for isolated unit tests.

    Never used in production; keeps unit tests fast and network-free.
    """

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def model_name(self) -> str:
        return "fake-hash-unit-test"

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self._dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class RecordingLLM(LLMProvider):
    """Fake LLM that records every prompt and returns scripted or extractive output."""

    def __init__(self, reply: str = "Mock grounded answer [Source 1].") -> None:
        self.reply = reply
        self.calls: list[dict] = []

    @property
    def provider_name(self) -> str:
        return "recording-mock"

    @property
    def model_name(self) -> str:
        return "mock-v1"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return self.reply
