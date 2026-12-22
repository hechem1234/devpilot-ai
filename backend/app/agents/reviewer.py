
import re

from app.llm.ollama_client import ollama_client

REQUIRE_ISSUES_SECTION_FOR_PASS = True
BLOCK_PASS_WITH_ISSUES = True

_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")
_STATUS_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:[*_`]*)\bSTATUS\b(?:[*_`]*)\s*:\s*(?:[*_`]*)(.+?)\s*$",
    re.IGNORECASE,
)
_SECTION_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:[*_`]*)\b(ISSUES|SUGGESTIONS)\b(?:[*_`]*)\s*:\s*(?:[*_`]*)(.*?)\s*$",
    re.IGNORECASE,
)
_NO_ISSUE_VALUES = {
    "none",
    "no issues",
    "no issues found",
    "no major issues",
    "n/a",
    "na",
}


def _strip_markdown_tokens(text: str) -> str:
    return text.strip().strip("*_`").strip()


def _is_meaningful_issue(text: str) -> bool:
    normalized = _strip_markdown_tokens(text).rstrip(".").strip().lower()
    return bool(normalized) and normalized not in _NO_ISSUE_VALUES


def parse_code_review(
    review_text: str,
    *,
    require_issues_section_for_pass: bool = REQUIRE_ISSUES_SECTION_FOR_PASS,
    block_pass_with_issues: bool = BLOCK_PASS_WITH_ISSUES,
) -> dict:
    """
    Parse a code review response safely.
    Defaults to blocking (passed=False) on missing, ambiguous, or unreadable status.
    """

    if not isinstance(review_text, str) or not review_text.strip():
        return {
            "status": "INVALID",
            "passed": False,
            "issues": ["Code review output is empty or unreadable."],
        }

    statuses: list[str] = []
    issues: list[str] = []
    has_issues_section = False
    current_section: str | None = None
    bullet_indent: int | None = None

    for raw_line in review_text.splitlines():
        if not raw_line.strip():
            bullet_indent = None
            continue

        line_indent = len(raw_line) - len(raw_line.lstrip())
        bullet_match = _BULLET_RE.match(raw_line)

        if bullet_match:
            bullet_indent = line_indent
            if current_section == "ISSUES":
                item = bullet_match.group(1).strip()
                if _is_meaningful_issue(item):
                    issues.append(item)
            continue

        section_match = _SECTION_LINE_RE.match(raw_line)
        if section_match:
            bullet_indent = None
            current_section = section_match.group(1).upper()
            if current_section == "ISSUES":
                has_issues_section = True
                inline_issue = section_match.group(2).strip()
                if _is_meaningful_issue(inline_issue):
                    issues.append(inline_issue)
            continue

        is_bullet_continuation = (
            current_section is not None
            and bullet_indent is not None
            and line_indent > bullet_indent
        )

        if not is_bullet_continuation:
            status_match = _STATUS_LINE_RE.match(raw_line)
            if status_match:
                bullet_indent = None
                raw_status = _strip_markdown_tokens(status_match.group(1)).upper()
                statuses.append(raw_status if raw_status in ("PASS", "FAIL") else "INVALID")
                continue

        if current_section == "ISSUES":
            cleaned_line = raw_line.strip()
            if _is_meaningful_issue(cleaned_line):
                issues.append(cleaned_line)

    if not statuses:
        return {
            "status": "INVALID",
            "passed": False,
            "issues": ["Code review output is missing a valid STATUS line."],
        }

    if len(statuses) > 1:
        return {
            "status": "INVALID",
            "passed": False,
            "issues": ["Code review output contains multiple STATUS lines."],
        }

    status = statuses[0]
    if status != "PASS":
        if status == "INVALID" and not issues:
            issues = ["Code review output has an invalid STATUS value."]
        elif status == "FAIL" and not issues:
            issues = ["Code review failed without detailed issues."]
        return {
            "status": status,
            "passed": False,
            "issues": issues,
        }

    if require_issues_section_for_pass and not has_issues_section:
        return {
            "status": "INVALID",
            "passed": False,
            "issues": ["Code review output is missing the ISSUES section."],
        }

    if block_pass_with_issues and issues:
        return {
            "status": "FAIL",
            "passed": False,
            "issues": issues,
        }

    return {
        "status": "PASS",
        "passed": True,
        "issues": issues,
    }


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
