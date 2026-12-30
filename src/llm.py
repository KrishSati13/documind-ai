"""Swappable LLM provider abstraction supporting Gemini, OpenAI, and Ollama."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import requests

from src.config import AppConfig
from src.models import ConfigurationError, LLMProviderError

logger = logging.getLogger("documind.llm")


class LLMProvider(ABC):
    """Unified generation interface so the RAG pipeline never depends on one vendor."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier such as 'gemini', 'openai', or 'ollama'."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Model identifier used for generation."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a response from system + user prompts."""


class GeminiProvider(LLMProvider):
    """Google Gemini provider via the official google-genai SDK."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ConfigurationError(
                "GEMINI_API_KEY is missing. Copy .env.example to .env and set GEMINI_API_KEY."
            )
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        from google.genai import types

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            return (response.text or "").strip()
        except Exception as exc:
            raise LLMProviderError(f"Gemini generation failed: {exc}") from exc


class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions provider."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        if not api_key or api_key == "your_openai_api_key_here":
            raise ConfigurationError(
                "OPENAI_API_KEY is missing. Copy .env.example to .env and set OPENAI_API_KEY."
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            return content.strip()
        except Exception as exc:
            raise LLMProviderError(f"OpenAI generation failed: {exc}") from exc


class OllamaProvider(LLMProvider):
    """Local Ollama HTTP provider for fully offline, private inference."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2") -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self._model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return (data.get("message", {}).get("content") or "").strip()
        except Exception as exc:
            raise LLMProviderError(
                f"Ollama request failed at {url}. Is Ollama running with model '{self._model}'? ({exc})"
            ) from exc


def create_llm_provider(config: AppConfig) -> LLMProvider:
    """Instantiate the active LLM provider strictly from configuration."""
    provider = config.llm_provider.lower()
    if provider == "gemini":
        return GeminiProvider(api_key=config.gemini_api_key, model=config.gemini_model)
    if provider == "openai":
        return OpenAIProvider(api_key=config.openai_api_key, model=config.openai_model)
    if provider == "ollama":
        return OllamaProvider(base_url=config.ollama_base_url, model=config.ollama_model)
    raise ConfigurationError(
        f"Unsupported LLM provider '{config.llm_provider}'. Choose 'gemini', 'openai', or 'ollama'."
    )
