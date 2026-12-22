
import pytest

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

import app.graph.workflow as workflow
import app.services.project_writer as project_writer


def fake_architecture(frontend, backend):
    return {
        "project_name": "Persistent Test",
        "overview": "Test architecture",
        "frontend": {
            "framework": frontend,
            "components": ["Home"]
        },
        "backend": {
            "framework": backend,
            "modules": ["API"]
        },
        "database": {
            "technology": "SQLite",
            "models": ["User"]
        },
        "api_endpoints": ["/users"],
        "project_structure": ["frontend/", "backend/"],
        "implementation_plan": ["Build application"],
        "assumptions": []
    }

async def fake_architecture_review(
    requirements,
    architecture,
    frontend_framework,
    backend_framework
):
    return {
        "status": "PASS",
        "issues": [],
        "corrections": [],
        "review_summary": "Architecture is valid."
    }
@pytest.mark.asyncio
async def test_workflow_survives_saver_restart(
    monkeypatch,
    tmp_path
):
    async def fake_analysis(prompt):
        return "Test requirements"

    async def fake_design(
        requirements,
        frontend_framework,
        backend_framework
    ):
        return fake_architecture(
            frontend_framework,
            backend_framework
        )
    async def fake_frontend(
        requirements,
        architecture,
        frontend_framework
    ):
        return {
            "package.json": '{"name": "test-frontend"}',
            "src/App.jsx": "export default function App() { return <h1>Test</h1>; }"
        }


    async def fake_backend(
        requirements,
        architecture,
        backend_framework
    ):
        return {
            "requirements.txt": "fastapi\nuvicorn",
            "app/main.py": "from fastapi import FastAPI\napp = FastAPI()"
        }

    async def fake_correct_architecture(
        requirements,
        architecture,
        review,
        frontend_framework,
        backend_framework
    ):
        return architecture

    async def fake_review_code(
        code,
        requirements,
        architecture,
        application_part
    ):
        return (
            "STATUS: PASS\n\n"
            "ISSUES:\n"
            "- None\n\n"
            "SUGGESTIONS:\n"
            "- None"
        )

    def fake_save(project_id, frontend_code, backend_code):
        project_dir = tmp_path / "generated_projects" / f"project_{project_id}"
        return {
            "project_directory": str(project_dir),
            "frontend_files": [str(project_dir / "frontend" / "src" / "App.jsx")],
            "backend_files": [str(project_dir / "backend" / "app" / "main.py")],
            "frontend_file": str(project_dir / "frontend" / "src" / "App.jsx"),
            "backend_file": str(project_dir / "backend" / "app" / "main.py"),
        }

    monkeypatch.setattr(
        project_writer,
        "GENERATED_PROJECTS_DIR",
        tmp_path / "generated_projects"
    )
    monkeypatch.setattr(
        workflow,
        "analyze_requirements",
        fake_analysis
    )

    monkeypatch.setattr(
        workflow,
        "design_architecture",
        fake_design
    )
    monkeypatch.setattr(
        workflow,
        "review_architecture",
        fake_architecture_review
    )
    monkeypatch.setattr(
        workflow,
        "correct_architecture",
        fake_correct_architecture
    )
    monkeypatch.setattr(
        workflow,
        "generate_frontend",
        fake_frontend
    )

    monkeypatch.setattr(
        workflow,
        "generate_backend_project",
        fake_backend
    )
    monkeypatch.setattr(
        workflow,
        "review_code",
        fake_review_code
    )
    monkeypatch.setattr(
        workflow,
        "save_generated_code",
        fake_save
    )

    database_path = str(
        tmp_path / "checkpoints.sqlite"
    )

    config = {
        "configurable": {
            "thread_id": "persistent-test-1"
        }
    }

    # First connection: start workflow and interrupt.
    async with AsyncSqliteSaver.from_conn_string(
        database_path
    ) as saver:

        graph = workflow.build_workflow(
            checkpointer=saver
        )

        result = await graph.ainvoke(
            {
                "project_id": 100,
                "user_prompt": "Create a test application",
                "frontend_framework": "react",
                "backend_framework": "fastapi"
            },
            config=config
        )

        assert "__interrupt__" in result

    # Second connection: resume the same workflow.
    async with AsyncSqliteSaver.from_conn_string(
        database_path
    ) as saver:

        graph = workflow.build_workflow(
            checkpointer=saver
        )

        result = await graph.ainvoke(
            Command(
                resume={
                    "approved": True,
                    "feedback": "Approved after restart"
                }
            ),
            config=config
        )

        assert result["approval_status"] == "approved"
        assert result["approval_feedback"] == (
            "Approved after restart"
        )
