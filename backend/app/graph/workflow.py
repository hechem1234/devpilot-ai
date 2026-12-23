
import json
import logging

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import InMemorySaver
from app.agents.architect import parse_architecture
from app.services.project_writer import save_generated_code
from app.graph.state import DevPilotState

from app.agents.requirement_analyst import analyze_requirements
from app.agents.architect import design_architecture

from app.agents.architecture_reviewer import (
    review_architecture,
    correct_architecture
)

from app.agents.frontend_developer import (
    FrontendGenerationError,
    generate_frontend,
)
from app.agents.backend_developer import generate_backend_project
from app.agents.reviewer import parse_code_review, review_code

logger = logging.getLogger(__name__)

MAX_ARCHITECTURE_REVIEWS = 3
HUMAN_APPROVAL_NODE = "human_approval"


class InvalidApprovalError(ValueError):
    """Raised when an architecture approval decision violates workflow rules."""


def initialize_workflow(state: DevPilotState) -> dict:

    prompt = state.get("user_prompt", "").strip()

    if not prompt:
        raise ValueError("The user prompt cannot be empty.")

    return {
        "approval_status": "pending",
        "approval_feedback": "",
        "generation_status": "started",
        "errors": [],
        "architecture_attempts": 0,
        "architecture_review_status": "pending",
        "architecture_issues": [],
        "architecture_corrections": []
    }


async def requirement_analyst_node(state: DevPilotState) -> dict:

    requirements = await analyze_requirements(
        state["user_prompt"]
    )

    return {"requirements": requirements}


async def architect_node(state: DevPilotState) -> dict:

    architecture = await design_architecture(
        requirements=state["requirements"],
        frontend_framework=state["frontend_framework"],
        backend_framework=state["backend_framework"]
    )

    return {"architecture": architecture}


async def architecture_reviewer_node(state: DevPilotState) -> dict:

    review = await review_architecture(
        requirements=state["requirements"],
        architecture=state["architecture"],
        frontend_framework=state["frontend_framework"],
        backend_framework=state["backend_framework"]
    )

    return {
        "architecture_review": review["review_summary"],
        "architecture_issues": review["issues"],
        "architecture_corrections": review["corrections"],
        "architecture_review_status": review["status"],
        "architecture_attempts": state.get("architecture_attempts", 0) + 1
    }



def architecture_review_router(state: DevPilotState) -> str:

    # If the user modified the architecture,
    # always return to human approval after reviewing it.
    if state.get("architecture_modified", False):
        return "human_approval"

    # Initial architecture passed validation.
    if state["architecture_review_status"] == "PASS":
        return "human_approval"

    # Initial architecture failed: try automatic correction.
    if state.get("architecture_attempts", 0) < MAX_ARCHITECTURE_REVIEWS:
        return "architecture_correction"

    # Maximum automatic correction attempts reached.
    return "human_approval"



async def architecture_correction_node(state: DevPilotState) -> dict:

    review = {
        "issues": state.get("architecture_issues", []),
        "corrections": state.get("architecture_corrections", [])
    }

    corrected_architecture = await correct_architecture(
        requirements=state["requirements"],
        architecture=state["architecture"],
        review=review,
        frontend_framework=state["frontend_framework"],
        backend_framework=state["backend_framework"]
    )

    return {
        "architecture": corrected_architecture,
        "generation_status": "architecture_corrected"
    }



def validate_approval_decision(
    state: dict,
    approved: bool,
    modified_architecture: dict | None,
) -> dict | None:
    """Validate an approval decision against workflow state."""
    if (
        approved
        and state.get("architecture_review_status") != "PASS"
        and modified_architecture is None
    ):
        raise InvalidApprovalError(
            "The architecture must pass review before approval."
        )

    if modified_architecture is None:
        return None

    if not isinstance(modified_architecture, dict):
        raise InvalidApprovalError("Modified architecture must be a JSON object.")

    try:
        validated_architecture = parse_architecture(
            json.dumps(modified_architecture)
        )
    except ValueError as exc:
        raise InvalidApprovalError(str(exc)) from exc

    if validated_architecture["frontend"]["framework"] != state.get("frontend_framework"):
        raise InvalidApprovalError("Frontend framework cannot be changed.")

    if validated_architecture["backend"]["framework"] != state.get("backend_framework"):
        raise InvalidApprovalError("Backend framework cannot be changed.")

    return validated_architecture


def human_approval_node(state: DevPilotState) -> dict:
    decision = interrupt({
        "type": "architecture_approval",
        "message": "Review, modify, approve or reject the architecture.",
        "architecture": state["architecture"],
        "review_status": state["architecture_review_status"],
        "review_summary": state.get("architecture_review", ""),
        "issues": state.get("architecture_issues", []),
        "corrections": state.get("architecture_corrections", []),
        "attempts": state.get("architecture_attempts", 0)
    })

    approved = decision.get("approved", False)
    feedback = decision.get("feedback", "")
    modified_architecture = decision.get("architecture")
    validated_architecture = validate_approval_decision(
        state=state,
        approved=approved,
        modified_architecture=modified_architecture,
    )
    if validated_architecture is not None:
        return {
            "architecture": validated_architecture,
            "architecture_modified": True,
            "approval_status": "pending_review" if approved else "rejected",
            "approval_feedback": feedback
        }

    return {
        "architecture_modified": False,
        "approval_status": "approved" if approved else "rejected",
        "approval_feedback": feedback
    }

def approval_router(state: DevPilotState) -> str:
    if state.get("approval_status") == "rejected":
        return END

    if state.get("architecture_modified", False):
        return "architecture_reviewer"

    if state.get("approval_status") == "approved":
        return "frontend_developer"

    return END


async def frontend_developer_node(state: DevPilotState) -> dict:
    try:
        files = await generate_frontend(
            requirements=state["requirements"],
            architecture=state["architecture"],
            frontend_framework=state["frontend_framework"]
        )
        return {"frontend_files": files}
    except (FrontendGenerationError, ValueError) as exc:
        logger.exception(
            "Frontend generation failed for project_id=%s",
            state.get("project_id"),
        )
        existing_errors = list(state.get("errors", []))
        return {
            "generation_status": "generation_failed",
            "errors": existing_errors + [f"[frontend] {exc}"],
        }


def frontend_generation_router(state: DevPilotState) -> str:
    if state.get("generation_status") == "generation_failed":
        return END
    return "frontend_reviewer"

def files_to_review_text(files: dict[str, str] | str) -> str:
    """Convert generated files into a single text for code review."""

    if isinstance(files, str):
        return files

    return "\n\n".join(
        f"FILE: {file_path}\n{content}"
        for file_path, content in files.items()
    )

def _evaluate_code_review(
    state: DevPilotState,
    review: str,
    review_field: str,
    part_label: str,
) -> dict:
    parsed = parse_code_review(review)
    updates: dict = {review_field: review}

    if not parsed["passed"]:
        existing_errors = list(state.get("errors", []))
        new_errors = [
            f"[{part_label}] {issue}"
            for issue in parsed["issues"]
        ] or [f"[{part_label}] Code review failed ({parsed['status']})."]
        updates["generation_status"] = "review_failed"
        updates["errors"] = existing_errors + new_errors

    return updates


def _route_after_code_review(
    state: DevPilotState,
    review_field: str,
    next_node: str,
) -> str:
    if state.get("generation_status") == "review_failed":
        return END

    if not parse_code_review(state.get(review_field, ""))["passed"]:
        return END

    return next_node


async def frontend_reviewer_node(state: DevPilotState) -> dict:
    code = files_to_review_text(state["frontend_files"])

    review = await review_code(
        code=code,
        requirements=state["requirements"],
        architecture=state["architecture"],
        application_part="frontend"
    )

    return _evaluate_code_review(
        state=state,
        review=review,
        review_field="frontend_review",
        part_label="frontend",
    )


def frontend_review_router(state: DevPilotState) -> str:
    return _route_after_code_review(
        state=state,
        review_field="frontend_review",
        next_node="backend_developer",
    )


async def backend_developer_node(state: DevPilotState) -> dict:
    files = await generate_backend_project(
        requirements=state["requirements"],
        architecture=state["architecture"],
        backend_framework=state["backend_framework"]
    )

    return {"backend_files": files}



async def backend_reviewer_node(state: DevPilotState) -> dict:
    code = files_to_review_text(state["backend_files"])

    review = await review_code(
        code=code,
        requirements=state["requirements"],
        architecture=state["architecture"],
        application_part="backend"
    )

    return _evaluate_code_review(
        state=state,
        review=review,
        review_field="backend_review",
        part_label="backend",
    )


def backend_review_router(state: DevPilotState) -> str:
    return _route_after_code_review(
        state=state,
        review_field="backend_review",
        next_node="project_writer",
    )


def project_writer_node(state: DevPilotState) -> dict:
    files = save_generated_code(
        project_id=state["project_id"],
        frontend_code=state["frontend_files"],
        backend_code=state["backend_files"]
    )

    return {
        "generated_files": files,
        "generation_status": "completed"
    }


def build_workflow(checkpointer=None):

    builder = StateGraph(DevPilotState)

    builder.add_node("initialize", initialize_workflow)
    builder.add_node("requirement_analyst", requirement_analyst_node)
    builder.add_node("architect", architect_node)

    builder.add_node("architecture_reviewer", architecture_reviewer_node)
    builder.add_node("architecture_correction", architecture_correction_node)

    builder.add_node(HUMAN_APPROVAL_NODE, human_approval_node)

    builder.add_node("frontend_developer", frontend_developer_node)
    builder.add_node("frontend_reviewer", frontend_reviewer_node)

    builder.add_node("backend_developer", backend_developer_node)
    builder.add_node("backend_reviewer", backend_reviewer_node)

    builder.add_node("project_writer", project_writer_node)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "requirement_analyst")
    builder.add_edge("requirement_analyst", "architect")
    builder.add_edge("architect", "architecture_reviewer")
    builder.add_conditional_edges(
        "architecture_reviewer",
        architecture_review_router,
        {
            "architecture_correction": "architecture_correction",
            "human_approval": HUMAN_APPROVAL_NODE
        }
    )
    builder.add_conditional_edges(
        HUMAN_APPROVAL_NODE,
        approval_router,
        {
            "architecture_reviewer": "architecture_reviewer",
            "frontend_developer": "frontend_developer",
            END: END
        }
    )

    builder.add_edge("architecture_correction", "architecture_reviewer")


    builder.add_conditional_edges(
        "frontend_developer",
        frontend_generation_router,
        {
            "frontend_reviewer": "frontend_reviewer",
            END: END
        }
    )
    builder.add_conditional_edges(
        "frontend_reviewer",
        frontend_review_router,
        {
            "backend_developer": "backend_developer",
            END: END
        }
    )
    builder.add_edge("backend_developer", "backend_reviewer")
    builder.add_conditional_edges(
        "backend_reviewer",
        backend_review_router,
        {
            "project_writer": "project_writer",
            END: END
        }
    )
    builder.add_edge("project_writer", END)

    if checkpointer is None:
        checkpointer = InMemorySaver()

    return builder.compile(checkpointer=checkpointer)


devpilot_graph = build_workflow()
