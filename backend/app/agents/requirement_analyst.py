
from app.llm.ollama_client import ollama_client


REQUIREMENT_ANALYST_PROMPT = """
You are the Requirement Analyst of DevPilot AI.

Your job is to analyze software project descriptions.

Analyze the user's request and produce a structured
requirements document with these sections:

1. PROJECT OVERVIEW
2. APPLICATION TYPE
3. TARGET USERS
4. CORE FEATURES
5. FUNCTIONAL REQUIREMENTS
6. NON-FUNCTIONAL REQUIREMENTS
7. TECHNICAL CONSTRAINTS
8. MISSING INFORMATION
9. ASSUMPTIONS

Instructions:
- Be precise and organized.
- Do not invent requirements.
- Clearly distinguish confirmed requirements from assumptions.
- Identify ambiguous or missing information.
- Use clear English.
- Do not generate source code.

User request:
"""


async def analyze_requirements(user_prompt: str) -> str:
    """
    Analyze a user's software project description
    using the local Ollama model.
    """

    if not user_prompt.strip():
        raise ValueError("The user prompt cannot be empty.")

    prompt = (
        REQUIREMENT_ANALYST_PROMPT
        + "\n"
        + user_prompt
    )

    result = await ollama_client.generate(prompt)

    return result.strip()
