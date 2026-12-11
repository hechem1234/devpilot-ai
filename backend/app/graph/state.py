
from typing import TypedDict


class DevPilotState(TypedDict, total=False):

    # Project information
    project_id: int
    user_prompt: str

    # Selected technologies
    frontend_framework: str
    backend_framework: str

    # Analysis and architecture
    requirements: str
    architecture: dict

    # Architecture review and automatic correction
    architecture_review: str
    architecture_issues: list[str]
    architecture_corrections: list[str]
    architecture_attempts: int
    architecture_review_status: str

    # Generated source code
    frontend_code: str
    backend_code: str

    # Code reviews
    frontend_review: str
    backend_review: str

    # Testing and errors
    test_results: dict
    errors: list[str]

    # Human approval
    approval_status: str
    approval_feedback: str

    # Workflow progress
    generation_status: str
    generated_files: dict
    architecture_modified: bool
    frontend_files: dict[str, str]
    backend_files: dict[str, str]