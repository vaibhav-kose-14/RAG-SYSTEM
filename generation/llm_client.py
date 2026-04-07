"""
generation/llm_client.py
Thin abstraction over LLM providers.
Supports:
  - OpenAI API (gpt-4o-mini, gpt-4o, etc.)
  - Ollama local models (Mistral, Llama 3, etc.)

Both expose a common .complete(system, user) → LLMResponse interface so the
generator doesn't need to know which provider is active.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from config.logging_config import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class LLMResponse:
    """Standardised response from any LLM provider."""
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


class BaseLLMClient(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_message: str) -> LLMResponse:
        """Send a prompt and return a structured response."""


class OpenAIClient(BaseLLMClient):
    """
    Calls the OpenAI Chat Completions API.
    Requires OPENAI_API_KEY in the environment.
    """

    def __init__(
        self,
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
        api_key: str = None,
    ):
        self.model = model or settings.LLM_MODEL
        self.temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE
        self.max_tokens = max_tokens or settings.LLM_MAX_TOKENS
        self._key = api_key or settings.OPENAI_API_KEY

        if not self._key:
            raise ValueError("OPENAI_API_KEY is not set in environment variables")

    def complete(self, system_prompt: str, user_message: str) -> LLMResponse:
        import time

        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Install openai: pip install openai")

        client = OpenAI(api_key=self._key)

        t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        choice = response.choices[0]
        usage = response.usage

        logger.debug(
            f"OpenAI [{self.model}] tokens: "
            f"{usage.prompt_tokens}→{usage.completion_tokens} | {latency_ms:.0f}ms"
        )

        return LLMResponse(
            text=choice.message.content.strip(),
            model=self.model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            latency_ms=latency_ms,
        )


class OllamaClient(BaseLLMClient):
    """
    Calls a locally running Ollama server (http://localhost:11434).
    Supports Mistral, Llama 3, Phi-3, and any model pulled via `ollama pull`.
    """

    def __init__(
        self,
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
        base_url: str = None,
    ):
        self.model = model or settings.LLM_MODEL
        self.temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE
        self.max_tokens = max_tokens or settings.LLM_MAX_TOKENS
        self.base_url = base_url or settings.OLLAMA_BASE_URL

    def complete(self, system_prompt: str, user_message: str) -> LLMResponse:
        import time

        try:
            import requests
        except ImportError:
            raise ImportError("Install requests: pip install requests")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": 4096,
            },
            "stream": False,
        }

        t0 = time.perf_counter()
        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000

        data = resp.json()
        text = data.get("message", {}).get("content", "").strip()

        # Ollama reports eval_count and prompt_eval_count
        completion_tokens = data.get("eval_count", 0)
        prompt_tokens = data.get("prompt_eval_count", 0)

        logger.debug(
            f"Ollama [{self.model}] tokens: {prompt_tokens}→{completion_tokens} | {latency_ms:.0f}ms"
        )

        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
        )


def get_llm_client() -> BaseLLMClient:
    """
    Return the configured LLM client.
    Controlled by LLM_PROVIDER in settings: 'openai' | 'ollama'
    """
    if settings.LLM_PROVIDER == "openai":
        return OpenAIClient()
    elif settings.LLM_PROVIDER == "ollama":
        return OllamaClient()
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {settings.LLM_PROVIDER!r}")
