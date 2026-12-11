
import httpx

from app.core.config import settings


class OllamaClient:
    """Client for communicating with the local Ollama API."""

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL
        self.model = settings.OLLAMA_MODEL

    async def generate(
        self,
        prompt: str,
        format: str | None = None,
        num_predict: int = 2048
    ) -> str:
        """Send a prompt to Ollama and return the model response."""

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

            result = response.json()
            print("\n========== OLLAMA GENERATION INFO ==========")
            print("Done:", result.get("done"))
            print("Done reason:", result.get("done_reason"))
            print("Prompt tokens:", result.get("prompt_eval_count"))
            print("Generated tokens:", result.get("eval_count"))
            print("============================================\n")

            return result["message"]["content"]


ollama_client = OllamaClient()
