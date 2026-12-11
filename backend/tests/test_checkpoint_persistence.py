
import pytest

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

import app.graph.workflow as workflow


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
        "generate_frontend",
        fake_frontend
    )

    monkeypatch.setattr(
        workflow,
        "generate_backend_project",
        fake_backend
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
