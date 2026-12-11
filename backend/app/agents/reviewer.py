
from app.llm.ollama_client import ollama_client


async def review_code(
    code: str,
    requirements: str,
    architecture: dict,
    application_part: str,
) -> str:
    """
    Review generated frontend or backend code.
    """

    prompt = f"""
You are a senior software code reviewer.

Review the following {application_part} code.

REQUIREMENTS:
{requirements}

APPROVED ARCHITECTURE:
{architecture}

GENERATED CODE:
{code}

Evaluate:
1. Does the code respect the requirements?
2. Does it follow the approved architecture?
3. Are there obvious syntax or logical errors?
4. Are important features missing?
5. Are there security or quality problems?

Return your review in this exact format:

STATUS: PASS or FAIL

ISSUES:
- List each important issue.
- If there are no issues, write: None

SUGGESTIONS:
- List useful improvements.

Do not claim that you executed the code.
"""

    response = await ollama_client.generate(prompt)

    if not response or not response.strip():
        raise ValueError("Code review returned an empty response.")

    return response.strip()
