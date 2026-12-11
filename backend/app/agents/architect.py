
import json

from app.llm.ollama_client import ollama_client


ARCHITECT_PROMPT = """
You are the Senior Software Architect of DevPilot AI.

Your mission is to transform software requirements into a
DETAILED, PRACTICAL and IMPLEMENTABLE full-stack architecture.

STRICT RULES:
1. Respect exactly the frontend and backend frameworks selected by the user.
2. Never replace the selected technologies.
3. Analyze ALL functional requirements.
4. Include the necessary frontend components and backend modules.
5. Define database models and their important fields.
6. Define REST API endpoints with HTTP methods and descriptions.
7. Provide a realistic project folder structure.
8. Provide an ordered implementation plan.
9. Separate confirmed requirements from assumptions.
10. Do not generate source code.
11. Never return empty arrays for required sections.
12. Return ONLY valid JSON. No Markdown or explanations.

REQUIRED JSON STRUCTURE:

{
    "project_name": "Application name",
    "overview": "Detailed application description",
    "frontend": {
        "framework": "Selected frontend framework",
        "components": [
            "ComponentName: responsibility and purpose"
        ]
    },
    "backend": {
        "framework": "Selected backend framework",
        "modules": [
            "ModuleName: responsibility and purpose"
        ]
    },
    "database": {
        "technology": "Selected database",
        "models": [
            "ModelName: important fields and relationships"
        ]
    },
    "api_endpoints": [
        {
            "method": "GET, POST, PUT, PATCH or DELETE",
            "path": "/api/resource",
            "description": "Purpose of this endpoint"
        }
    ],
    "project_structure": [
        "frontend/src/components/",
        "backend/app/"
    ],
    "implementation_plan": [
        "Step 1: ...",
        "Step 2: ..."
    ],
    "assumptions": [
        "Assumptions that are not explicitly confirmed"
    ]
}

ARCHITECTURE QUALITY REQUIREMENTS:

- Frontend: identify pages, reusable components, forms,
  navigation and state management where appropriate.
- Backend: identify API routes, business logic,
  authentication and validation where required.
- Database: identify entities, fields and relationships.
- API: include endpoints for the main application features.
- Project structure: include meaningful folders and files.
- Implementation plan: give ordered development steps.

IMPORTANT:
Every architecture section must contain useful information.
Do not invent unnecessary features.
Use the requirements as the primary source of truth.
"""


def parse_architecture(raw_response: str) -> dict:
    """Extract and validate the JSON architecture."""

    cleaned = raw_response.strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        if lines[-1].strip().startswith("```"):
            lines = lines[:-1]

        lines = lines[1:]
        cleaned = "\n".join(lines).strip()

    try:
        architecture = json.loads(cleaned)

    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1:
            raise ValueError(
                "The AI did not return a valid JSON architecture."
            )

        try:
            architecture = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as error:
            raise ValueError(
                "The AI returned malformed architecture JSON."
            ) from error

    if not isinstance(architecture, dict):
        raise ValueError("Architecture must be a JSON object.")

    required_sections = [
        "project_name",
        "overview",
        "frontend",
        "backend",
        "database",
        "api_endpoints",
        "project_structure",
        "implementation_plan",
        "assumptions"
    ]

    missing_sections = [
        section for section in required_sections
        if section not in architecture
    ]

    if missing_sections:
        raise ValueError(
            f"Architecture is missing sections: {missing_sections}"
        )

    # Validate basic text fields.
    for field in ("project_name", "overview"):
        if not isinstance(architecture[field], str) or not architecture[field].strip():
            raise ValueError(f"Architecture field '{field}' is empty or invalid.")

    # Validate frontend.
    frontend = architecture["frontend"]

    if not isinstance(frontend, dict):
        raise ValueError("Invalid frontend architecture section.")

    if not isinstance(frontend.get("components"), list) or not frontend["components"]:
        raise ValueError("Frontend components must not be empty.")

    # Validate backend.
    backend = architecture["backend"]

    if not isinstance(backend, dict):
        raise ValueError("Invalid backend architecture section.")

    if not isinstance(backend.get("modules"), list) or not backend["modules"]:
        raise ValueError("Backend modules must not be empty.")

    # Validate database.
    database = architecture["database"]

    if not isinstance(database, dict):
        raise ValueError("Invalid database architecture section.")

    if not isinstance(database.get("models"), list) or not database["models"]:
        raise ValueError("Database models must not be empty.")

    # Validate API endpoints.
    if not isinstance(architecture["api_endpoints"], list):
        raise ValueError("API endpoints must be a list.")

    if not architecture["api_endpoints"]:
        raise ValueError("API endpoints must not be empty.")

    # Validate project structure.
    if not isinstance(architecture["project_structure"], list):
        raise ValueError("Project structure must be a list.")

    if not architecture["project_structure"]:
        raise ValueError("Project structure must not be empty.")

    # Validate implementation plan.
    if not isinstance(architecture["implementation_plan"], list):
        raise ValueError("Implementation plan must be a list.")

    if not architecture["implementation_plan"]:
        raise ValueError("Implementation plan must not be empty.")

    # Validate assumptions.
    if not isinstance(architecture["assumptions"], list):
        raise ValueError("Assumptions must be a list.")

    return architecture


async def design_architecture(
    requirements: str,
    frontend_framework: str,
    backend_framework: str
) -> dict:
    """
    Generate and validate a detailed technical architecture.
    The selected frameworks are enforced by DevPilot.
    """

    if not requirements.strip():
        raise ValueError("Requirements cannot be empty.")

    if frontend_framework not in ("react", "angular", "vue"):
        raise ValueError("Unsupported frontend framework.")

    if backend_framework not in ("fastapi", "nodejs"):
        raise ValueError("Unsupported backend framework.")

    prompt = f"""
{ARCHITECT_PROMPT}

TECHNOLOGY CONSTRAINTS:

Frontend framework: {frontend_framework}
Backend framework: {backend_framework}

You MUST use these exact technologies.

ANALYZED REQUIREMENTS:
{requirements}

Now generate the complete architecture as valid JSON.
Remember: all required sections must contain useful information.
"""

    raw_response = await ollama_client.generate(prompt)

    architecture = parse_architecture(raw_response)

    # Enforce the technologies selected by the user.
    architecture["frontend"]["framework"] = frontend_framework
    architecture["backend"]["framework"] = backend_framework

    return architecture
