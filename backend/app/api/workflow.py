
import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from langgraph.types import Command

from app.database.session import get_db
from app.database.models import Project
from app.schemas.workflow import GenerationRequest, ApprovalRequest
from app.graph.runtime import workflow_runtime
from app.graph.workflow import (
    HUMAN_APPROVAL_NODE,
    InvalidApprovalError,
    validate_approval_decision,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/projects",
    tags=["Project Generation"]
)


def get_project_or_404(project_id: int, db: Session):
    project = db.query(Project).filter(
        Project.id == project_id
    ).first()

    if project is None:
        raise HTTPException(
            status_code=404,
            detail="Project not found."
        )

    return project


def get_workflow_config(project_id: int):
    return {
        "configurable": {
            "thread_id": f"project-{project_id}"
        }
    }


def build_workflow_response(project_id: int, result: dict):
    return {
        "project_id": project_id,
        "status": result.get("approval_status"),
        "generation_status": result.get("generation_status"),
        "approval_feedback": result.get("approval_feedback", ""),

        "architecture": result.get("architecture"),
        "architecture_review": result.get("architecture_review"),
        "architecture_review_status": result.get(
            "architecture_review_status"
        ),
        "architecture_issues": result.get("architecture_issues", []),
        "architecture_corrections": result.get(
            "architecture_corrections", []
        ),
        "architecture_attempts": result.get("architecture_attempts", 0),

        # Multi-file generation
        "frontend_files": result.get("frontend_files", {}),
        "frontend_review": result.get("frontend_review"),

        "backend_files": result.get("backend_files", {}),
        "backend_review": result.get("backend_review"),

        # Backward compatibility
        "frontend_code": result.get("frontend_code"),
        "backend_code": result.get("backend_code"),

        "errors": result.get("errors", []),
        "generated_files": result.get("generated_files"),
    }


@router.post("/{project_id}/generate")
async def generate_project(
    project_id: int,
    request: GenerationRequest,
    db: Session = Depends(get_db)
):
    project = get_project_or_404(project_id, db)

    config = get_workflow_config(project_id)
    graph = workflow_runtime.graph

    if graph is None:
        raise HTTPException(
            status_code=503,
            detail="Workflow engine is not initialized."
        )

    try:
        result = await graph.ainvoke(
            {
                "project_id": project.id,
                "user_prompt": request.prompt,
                "frontend_framework": project.frontend_framework,
                "backend_framework": project.backend_framework
            },
            config=config
        )

        interruptions = result.get("__interrupt__", [])

        if interruptions:
            return {
                "status": "waiting_for_approval",
                "project_id": project_id,
                "approval": interruptions[0].value
            }

        return build_workflow_response(project_id, result)

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Workflow execution failed: {str(error)}"
        )


def _no_pending_approval_detail(snapshot) -> str:
    if snapshot is None or not getattr(snapshot, "values", None):
        return (
            "No pending approval for this project: generation has not been "
            "started yet. Run /generate first."
        )

    values = snapshot.values
    approval_status = values.get("approval_status")
    generation_status = values.get("generation_status")

    if approval_status == "rejected":
        return (
            "No pending approval for this project: the architecture was "
            "rejected. Re-run /generate to start a new workflow."
        )

    if generation_status == "completed":
        return (
            "No pending approval for this project: generation is already "
            "completed. Re-run /generate to start a new workflow."
        )

    if generation_status in ("generation_failed", "review_failed"):
        return (
            "No pending approval for this project: the previous workflow "
            f"ended with status '{generation_status}'. "
            "Re-run /generate to start a new workflow."
        )

    return (
        "This project does not have a pending approval. "
        "Re-run /generate to start a new workflow."
    )


@router.post("/{project_id}/approval")
async def approve_architecture(
    project_id: int,
    request: ApprovalRequest,
    db: Session = Depends(get_db)
):
    get_project_or_404(project_id, db)

    config = get_workflow_config(project_id)
    graph = workflow_runtime.graph

    if graph is None:
        raise HTTPException(
            status_code=503,
            detail="Workflow engine is not initialized."
        )

    try:
        snapshot = await graph.aget_state(config)
    except Exception as error:
        logger.exception(
            "Failed to read workflow state for project_id=%s",
            project_id,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to check workflow state: {error}",
        ) from error

    next_nodes = tuple(getattr(snapshot, "next", ()) or ())
    interrupts = tuple(getattr(snapshot, "interrupts", ()) or ())

    if HUMAN_APPROVAL_NODE not in next_nodes or not interrupts:
        raise HTTPException(
            status_code=409,
            detail=_no_pending_approval_detail(snapshot),
        )

    try:
        validate_approval_decision(
            state=snapshot.values or {},
            approved=request.approved,
            modified_architecture=request.architecture,
        )
    except InvalidApprovalError as error:
        raise HTTPException(
            status_code=409,
            detail=f"Invalid approval request: {error}",
        ) from error

    try:
        result = await graph.ainvoke(
            Command(
                resume={
                    "approved": request.approved,
                    "feedback": request.feedback,
                    "architecture": request.architecture
                }
            ),
            config=config
        )
    except InvalidApprovalError as error:
        raise HTTPException(
            status_code=409,
            detail=f"Invalid approval request: {error}",
        ) from error
    except httpx.HTTPError as error:
        logger.exception(
            "AI service HTTP error during approval workflow for project_id=%s",
            project_id,
        )
        raise HTTPException(
            status_code=502,
            detail=f"AI service error during project generation: {error}",
        ) from error
    except Exception as error:
        logger.exception(
            "Unexpected error during approval workflow for project_id=%s",
            project_id,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Project generation failed: {error}",
        ) from error

    payload = build_workflow_response(project_id, result)
    if result.get("generation_status") == "generation_failed":
        errors = result.get("errors") or ["Unknown generation error."]
        return JSONResponse(
            status_code=500,
            content={
                **payload,
                "detail": f"Project generation failed: {'; '.join(errors)}",
            },
        )

    return payload
