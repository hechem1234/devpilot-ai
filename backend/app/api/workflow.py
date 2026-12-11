
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from langgraph.types import Command

from app.database.session import get_db
from app.database.models import Project
from app.schemas.workflow import GenerationRequest, ApprovalRequest
from app.graph.runtime import workflow_runtime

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

        return build_workflow_response(project_id, result)

    except Exception as error:
        raise HTTPException(
            status_code=409,
            detail=(
                "Unable to process approval. Check whether this "
                "project has a pending approval. Details: "
                f"{str(error)}"
            )
        )
