from fastapi.testclient import TestClient

import app.graph.workflow as workflow
from app.main import app


def test_api_workflow_blocks_when_backend_review_fails(monkeypatch, tmp_path):
    async def fake_analysis(prompt):
        return "Task management requirements"

    async def fake_design(requirements, frontend_framework, backend_framework):
        return {
            "project_name": "Task App",
            "overview": "Simple task manager",
            "frontend": {
                "framework": frontend_framework,
                "components": ["TaskList"],
            },
            "backend": {
                "framework": backend_framework,
                "modules": ["Tasks"],
            },
            "database": {
                "technology": "SQLite",
                "models": ["Task"],
            },
            "api_endpoints": ["/tasks"],
            "project_structure": ["frontend/", "backend/"],
            "implementation_plan": ["Build API"],
            "assumptions": [],
        }

    async def fake_architecture_review(
        requirements,
        architecture,
        frontend_framework,
        backend_framework,
    ):
        return {
            "status": "PASS",
            "issues": [],
            "corrections": [],
            "review_summary": "Architecture is valid.",
        }

    async def fake_correct_architecture(
        requirements,
        architecture,
        review,
        frontend_framework,
        backend_framework,
    ):
        return architecture

    async def fake_frontend(requirements, architecture, frontend_framework):
        return {
            "package.json": '{"name": "task-frontend"}',
            "src/App.jsx": "export default function App() { return <h1>Tasks</h1>; }",
        }

    async def fake_backend(requirements, architecture, backend_framework):
        return {
            "requirements.txt": "fastapi\nuvicorn",
            "app/main.py": "from fastapi import FastAPI\napp = FastAPI()",
        }

    async def fake_review_code(code, requirements, architecture, application_part):
        if application_part == "backend":
            return (
                "STATUS: FAIL\n\n"
                "ISSUES:\n"
                "- Missing database session close\n\n"
                "SUGGESTIONS:\n"
                "- Use dependency injection"
            )
        return "STATUS: PASS\nISSUES:\n- None\nSUGGESTIONS:\n- None"

    writer_called = False

    def tracking_save(project_id, frontend_code, backend_code):
        nonlocal writer_called
        writer_called = True
        return {}

    monkeypatch.setattr(workflow, "analyze_requirements", fake_analysis)
    monkeypatch.setattr(workflow, "design_architecture", fake_design)
    monkeypatch.setattr(workflow, "review_architecture", fake_architecture_review)
    monkeypatch.setattr(workflow, "correct_architecture", fake_correct_architecture)
    monkeypatch.setattr(workflow, "generate_frontend", fake_frontend)
    monkeypatch.setattr(workflow, "generate_backend_project", fake_backend)
    monkeypatch.setattr(workflow, "review_code", fake_review_code)
    monkeypatch.setattr(workflow, "save_generated_code", tracking_save)

    with TestClient(app) as client:
        project_resp = client.post(
            "/projects/",
            json={
                "name": "Review Fail API Test",
                "description": "Backend review failure integration test",
                "frontend_framework": "react",
                "backend_framework": "fastapi",
            },
        )
        assert project_resp.status_code == 201
        project_id = project_resp.json()["id"]

        gen_resp = client.post(
            f"/projects/{project_id}/generate",
            json={"prompt": "Create a task manager web application with REST API"},
        )
        assert gen_resp.status_code == 200
        assert gen_resp.json()["status"] == "waiting_for_approval"

        approval_resp = client.post(
            f"/projects/{project_id}/approval",
            json={"approved": True, "feedback": "Proceed"},
        )
        assert approval_resp.status_code == 200
        data = approval_resp.json()

    assert data["generation_status"] == "review_failed"
    assert any("Missing database session close" in err for err in data["errors"])
    assert not data.get("generated_files")
    assert writer_called is False
    assert not (tmp_path / "generated_projects").exists()
