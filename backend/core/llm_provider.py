"""Groq LLM provider with bounded retries and fail-fast authentication errors."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import httpx

from backend.config import Settings
from backend.exceptions import ProviderAuthError, ProviderError
from backend.logging_config import get_logger

logger = get_logger(__name__)


class LLMProvider(ABC):
    """Abstract interface for grounded answer generation."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short provider identifier (e.g., 'groq')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model name."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text answer from system and user prompts."""

    @abstractmethod
    def check_health(self) -> tuple[bool, str]:
        """Return (is_configured, status_message) without exposing secrets."""


class GroqProvider(LLMProvider):
    """OpenAI-compatible Groq REST provider (API key stays strictly on backend)."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "qwen/qwen3.8-27b",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 30.0,
        max_retries: int = 1,
    ) -> None:
        if not api_key:
            raise ProviderError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        self._api_key = api_key
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)

    @property
    def provider_name(self) -> str:
        return "groq"

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        endpoint = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model_name,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        total_attempts = 1 + self._max_retries

        for attempt in range(total_attempts):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(endpoint, headers=headers, json=payload)
                    response.raise_for_status()
                break
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                if status_code in (401, 403):
                    logger.error(
                        "Groq auth failed model=%s http=%d",
                        self._model_name,
                        status_code,
                    )
                    raise ProviderAuthError(
                        f"Groq authentication failed (HTTP {status_code}). "
                        "Check GROQ_API_KEY in backend environment variables."
                    ) from exc

                retryable = status_code == 429 or status_code >= 500
                hint = " (rate limit reached)" if status_code == 429 else ""
                err = ProviderError(
                    f"Groq API error HTTP {status_code} (model={self._model_name}){hint}."
                )
                if retryable and attempt + 1 < total_attempts:
                    delay = min(1.5, 0.4 * (2**attempt))
                    logger.warning(
                        "Retrying Groq model=%s http=%d attempt=%d/%d delay=%.1fs",
                        self._model_name,
                        status_code,
                        attempt + 1,
                        total_attempts,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise err from exc
            except httpx.HTTPError as exc:
                err = ProviderError(
                    f"Groq request failed (model={self._model_name}): {exc.__class__.__name__}"
                )
                if attempt + 1 < total_attempts:
                    delay = min(1.5, 0.4 * (2**attempt))
                    logger.warning(
                        "Retrying Groq model=%s error=%s attempt=%d/%d delay=%.1fs",
                        self._model_name,
                        exc.__class__.__name__,
                        attempt + 1,
                        total_attempts,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise err from exc

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("Groq returned no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("Groq returned an empty response.")
        return content.strip()

    def check_health(self) -> tuple[bool, str]:
        return True, f"Configured (model={self._model_name})"


class UnconfiguredLLMProvider(LLMProvider):
    """Returned when GROQ_API_KEY is unset so FastAPI boots and reports health cleanly."""

    def __init__(self, provider_name: str, model_name: str, env_var: str) -> None:
        self._provider_name = provider_name
        self._model_name = model_name
        self._env_var = env_var

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise ProviderError(
            f"{self._env_var} is not set. Add it to .env and restart the backend."
        )

    def check_health(self) -> tuple[bool, str]:
        return False, f"Missing {self._env_var}"


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured Groq LLM provider from application settings."""
    if not settings.groq_api_key:
        return UnconfiguredLLMProvider("groq", settings.groq_model, "GROQ_API_KEY")
    return GroqProvider(
        api_key=settings.groq_api_key,
        model_name=settings.groq_model,
        base_url=settings.groq_base_url,
        timeout_seconds=settings.llm_request_timeout,
        max_retries=settings.llm_max_retries,
    )
