
import json

from app.llm.ollama_client import ollama_client
from app.agents.architect import parse_architecture


ARCHITECTURE_REVIEW_PROMPT = """
You are a Senior Software Architecture Reviewer.

Your mission is to verify that the proposed architecture correctly
implements the user's requirements.

THE USER REQUIREMENTS ARE THE SOURCE OF TRUTH.

REVIEW RULES:

1. Requirements:
   - Verify that all requested functional requirements are covered.
   - Do not invent additional features.
   - Do not consider optional features mandatory.
   - Do not reject a simple architecture because it does not
     implement features the user never requested.

2. Security:
   - Evaluate security according to the actual application requirements.
   - Authentication is required ONLY if requested by the user
     or necessary for an explicitly requested feature.
   - Authorization and user roles are required ONLY when the
     application needs different permissions or user access levels.
   - Do not require login, registration, JWT, RBAC, users or roles
     for applications that do not need them.
   - Identify genuine security vulnerabilities in the proposed design.
   - Never recommend adding unnecessary security features.

3. Database:
   - Verify that the required data models and fields exist.
   - Check relationships and foreign keys when applicable.
   - Avoid unnecessary models and relationships.

4. API:
   - Verify that all required operations have appropriate endpoints.
   - Check HTTP methods and REST conventions.
   - Do not require endpoints unrelated to the requirements.

5. Frontend:
   - Verify that the required pages and components exist.
   - Check that the frontend can communicate with the backend.
   - Do not require unnecessary pages or components.

6. Project structure:
   - Verify that the structure is logical and consistent
     with the selected technologies.

IMPORTANT DECISION RULES:

- Only report concrete and relevant architectural problems.
- Distinguish genuine problems from optional improvements.
- Missing optional features must never cause FAIL.
- Do not impose authentication, authorization, users, roles,
  real-time updates or other features unless justified by
  the original requirements.
- Do not change the selected frameworks.
- If all important requirements are covered and there are no
  critical architectural problems, return PASS.
- Return FAIL only when concrete problems prevent the architecture
  from correctly implementing the requested application.
- A simple project must be allowed to have a simple architecture.

Return ONLY valid JSON.

Required JSON format:

{
    "status": "PASS or FAIL",
    "issues": [
        "Description of a concrete problem"
    ],
    "corrections": [
        "Exact correction that should be applied"
    ],
    "review_summary": "Short explanation of the review"
}
"""


def parse_review(raw_response: str) -> dict:
    """Parse and validate the architecture review."""

    cleaned = raw_response.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        if lines[-1].strip().startswith("```"):
            lines = lines[:-1]

        cleaned = "\n".join(lines[1:]).strip()

    try:
        result = json.loads(cleaned)

    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("The reviewer did not return valid JSON.")

        result = json.loads(cleaned[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("Architecture review must be a JSON object.")

    if result.get("status") not in ("PASS", "FAIL"):
        raise ValueError("Review status must be PASS or FAIL.")

    if not isinstance(result.get("issues"), list):
        raise ValueError("Review issues must be a list.")

    if not isinstance(result.get("corrections"), list):
        raise ValueError("Review corrections must be a list.")

    if not isinstance(result.get("review_summary"), str):
        raise ValueError("Review summary must be a string.")

    if result["status"] == "PASS" and result["issues"]:
        raise ValueError("A PASS review cannot contain unresolved issues.")

    if result["status"] == "FAIL" and not result["issues"]:
        raise ValueError("A FAIL review must contain at least one issue.")

    return result


async def review_architecture(
    requirements: str,
    architecture: dict,
    frontend_framework: str,
    backend_framework: str
) -> dict:
    """Review the architecture using the local LLM."""

    prompt = f"""
{ARCHITECTURE_REVIEW_PROMPT}

SELECTED FRONTEND:
{frontend_framework}

SELECTED BACKEND:
{backend_framework}

REQUIREMENTS:
{requirements}

PROPOSED ARCHITECTURE:
{json.dumps(architecture, indent=2)}

Review the architecture and return the required JSON.
"""

    raw_response = await ollama_client.generate(prompt)

    return parse_review(raw_response)

async def correct_architecture(
    requirements: str,
    architecture: dict,
    review: dict,
    frontend_framework: str,
    backend_framework: str
) -> dict:
    """Correct the architecture using the reviewer's feedback."""

    prompt = f"""
You are a Senior Software Architect.

Your task is to correct an existing software architecture.

ORIGINAL REQUIREMENTS:
{requirements}

SELECTED FRONTEND:
{frontend_framework}

SELECTED BACKEND:
{backend_framework}

CURRENT ARCHITECTURE:
{json.dumps(architecture, indent=2)}

REVIEWER ISSUES:
{json.dumps(review["issues"], indent=2)}

SUGGESTED CORRECTIONS:
{json.dumps(review["corrections"], indent=2)}

INSTRUCTIONS:
- Fix every identified issue.
- Preserve all original functional requirements.
- Keep the selected frontend and backend frameworks.
- Improve database relationships and API design where needed.
- Do not remove existing required features.
- Return the complete architecture using the same JSON structure.
- All required sections must contain useful information.
- Return ONLY valid JSON.
"""

    raw_response = await ollama_client.generate(prompt)

    corrected = parse_architecture(raw_response)

    corrected["frontend"]["framework"] = frontend_framework
    corrected["backend"]["framework"] = backend_framework

    return corrected
