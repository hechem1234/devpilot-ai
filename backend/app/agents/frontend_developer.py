
import json
from pathlib import PurePosixPath

from app.llm.ollama_client import ollama_client


class FrontendGenerationError(RuntimeError):
    """Raised when frontend generation fails."""


class FrontendGenerationTruncatedError(FrontendGenerationError):
    """Raised when Ollama truncates the frontend generation output."""


def parse_frontend_files(response: str) -> dict[str, str]:
    """Parse and validate the generated frontend files."""

    if not response or not response.strip():
        raise ValueError("Frontend generation returned empty output.")

    cleaned = response.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1])

    try:
        files = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Frontend generation did not return valid JSON."
        ) from exc

    if not isinstance(files, dict) or not files:
        raise ValueError("Frontend output must be a non-empty JSON object.")

    for file_path, content in files.items():

        if not isinstance(file_path, str):
            raise ValueError("Every frontend file path must be a string.")

        path = PurePosixPath(file_path)

        if (
            path.is_absolute()
            or ".." in path.parts
            or not path.parts
        ):
            raise ValueError(f"Invalid frontend file path: {file_path}")

        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Empty or invalid file content: {file_path}")

    return files


async def generate_frontend(
    requirements: str,
    architecture: dict,
    frontend_framework: str,
) -> dict[str, str]:
    """
    Generate a complete multi-file frontend project.
    """

    prompt = f"""
You are a senior frontend software engineer.

Build a complete frontend application using the selected framework.

REQUIREMENTS:
{requirements}

APPROVED ARCHITECTURE:
{json.dumps(architecture, indent=2)}

SELECTED FRAMEWORK:
{frontend_framework}

INSTRUCTIONS:

1. Follow the approved architecture.
2. Generate multiple organized source files.
3. Include the application entry point.
4. Include reusable components and pages.
5. Include styles and necessary configuration files.
6. Include package.json with required dependencies.
7. Implement the actual application functionality.
8. Use responsive and accessible UI.
9. Do not invent backend API endpoints.
10. Organize files using appropriate framework conventions.
11. Generate complete file contents, not placeholders.

FRAMEWORK RULES:

- React: use JSX and a standard React project structure.
- Angular: use Angular components, modules or standalone components
  according to the selected architecture.
- Vue: use Vue single-file components (.vue).

OUTPUT FORMAT:

Return ONLY one valid JSON object.

The JSON object must map relative file paths to their complete source code.

Example:
{{
  "package.json": "{{\\"scripts\\": {{\\"dev\\": \\"vite\\"}}}}",
  "src/App.jsx": "export default function App() {{ return <h1>Hello</h1>; }}"
}}

Do not use Markdown fences.
Do not add explanations outside the JSON.
"""

    response = await ollama_client.generate_with_metadata(
        prompt,
        format="json"
    )

    if response.is_truncated:
        raise FrontendGenerationTruncatedError(
            "Frontend generation output was truncated "
            f"(done_reason={response.done_reason!r}, "
            f"done={response.done!r}, "
            f"eval_count={response.eval_count!r})."
        )

    try:
        return parse_frontend_files(response.content)
    except ValueError as exc:
        raise FrontendGenerationError(str(exc)) from exc
