
import logging
from dataclasses import dataclass

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OllamaResponse:
    """Structured response returned by Ollama /api/chat."""

    content: str
    done: bool | None = None
    done_reason: str | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None

    @property
    def is_truncated(self) -> bool:
        """Return True if Ollama stopped early due to token limit or incomplete generation."""
        normalized_reason = (
            self.done_reason.strip().lower()
            if isinstance(self.done_reason, str)
            else None
        )
        return normalized_reason == "length" or self.done is False


class OllamaClient:
    """Client for communicating with the local Ollama API."""

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL
        self.model = settings.OLLAMA_MODEL

    def _parse_chat_result(self, result: dict) -> OllamaResponse:
        """Extract content and metadata from an Ollama /api/chat JSON payload."""
        if not isinstance(result, dict):
            raise ValueError("Invalid Ollama response: expected a JSON object.")

        message = result.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        error_detail = result.get("error")

        if error_detail and (not isinstance(content, str) or not content):
            raise ValueError(f"Ollama returned an error: {error_detail}")

        if not isinstance(content, str):
            raise ValueError(
                "Invalid Ollama response: missing 'message.content'."
            )

        done = result.get("done")
        done_reason = result.get("done_reason")
        prompt_eval_count = result.get("prompt_eval_count")
        eval_count = result.get("eval_count")

        logger.info(
            "Ollama generation info: done=%s done_reason=%s "
            "prompt_tokens=%s generated_tokens=%s",
            done,
            done_reason,
            prompt_eval_count,
            eval_count,
        )

        return OllamaResponse(
            content=content,
            done=done,
            done_reason=done_reason,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
        )

    async def generate_with_metadata(
        self,
        prompt: str,
        format: str | None = None,
        num_predict: int = 2048
    ) -> OllamaResponse:
        """Send a prompt to Ollama and return the response content and metadata."""

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "num_predict": num_predict
            }
        }

        if format is not None:
            payload["format"] = format

        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(
                f"{self.base_url}/api/chat",
                json=payload
            )

            response.raise_for_status()

            return self._parse_chat_result(response.json())

    async def generate(
        self,
        prompt: str,
        format: str | None = None,
        num_predict: int = 2048
    ) -> str:
        """Send a prompt to Ollama and return the model response."""
        result = await self.generate_with_metadata(
            prompt,
            format=format,
            num_predict=num_predict,
        )
        return result.content


ollama_client = OllamaClient()
