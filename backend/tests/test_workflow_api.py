import logging

import httpx
from fastapi.testclient import TestClient

import app.graph.runtime as runtime
import app.graph.workflow as workflow
from app.agents.frontend_developer import FrontendGenerationTruncatedError
from app.main import app


def _setup_api_mocks(
    monkeypatch,
    *,
    architecture_review_status: str = "PASS",
    backend_review_fail: bool = False,
    frontend_fn=None,
    backend_fn=None,
):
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
        if architecture_review_status == "FAIL":
            return {
                "status": "FAIL",
                "issues": ["Missing error handling"],
                "corrections": ["Add error handling"],
                "review_summary": "Architecture failed review.",
            }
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

    async def default_frontend(requirements, architecture, frontend_framework):
        return {
            "package.json": '{"name": "task-frontend"}',
            "src/App.jsx": "export default function App() { return <h1>Tasks</h1>; }",
        }

    async def default_backend(requirements, architecture, backend_framework):
        return {
            "requirements.txt": "fastapi\nuvicorn",
            "app/main.py": "from fastapi import FastAPI\napp = FastAPI()",
        }

    async def fake_review_code(code, requirements, architecture, application_part):
        if backend_review_fail and application_part == "backend":
            return (
                "STATUS: FAIL\n\n"
                "ISSUES:\n"
                "- Missing database session close\n\n"
                "SUGGESTIONS:\n"
                "- Use dependency injection"
            )
        return "STATUS: PASS\nISSUES:\n- None\nSUGGESTIONS:\n- None"

    state = {"writer_called": False}

    def tracking_save(project_id, frontend_code, backend_code):
        state["writer_called"] = True
        return {
            "project_directory": f"project_{project_id}",
            "frontend_files": ["frontend/src/App.jsx"],
            "backend_files": ["backend/app/main.py"],
            "frontend_file": "frontend/src/App.jsx",
            "backend_file": "backend/app/main.py",
        }

    monkeypatch.setattr(workflow, "analyze_requirements", fake_analysis)
    monkeypatch.setattr(workflow, "design_architecture", fake_design)
    monkeypatch.setattr(workflow, "review_architecture", fake_architecture_review)
    monkeypatch.setattr(workflow, "correct_architecture", fake_correct_architecture)
    monkeypatch.setattr(
        workflow,
        "generate_frontend",
        frontend_fn or default_frontend,
    )
    monkeypatch.setattr(
        workflow,
        "generate_backend_project",
        backend_fn or default_backend,
    )
    monkeypatch.setattr(workflow, "review_code", fake_review_code)
    monkeypatch.setattr(workflow, "save_generated_code", tracking_save)
    return state


def _create_project(client: TestClient, name: str) -> int:
    resp = client.post(
        "/projects/",
        json={
            "name": name,
            "description": f"{name} description",
            "frontend_framework": "react",
            "backend_framework": "fastapi",
        },
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def test_api_workflow_blocks_when_backend_review_fails(monkeypatch, tmp_path):
    state = _setup_api_mocks(monkeypatch, backend_review_fail=True)
    monkeypatch.setattr(
        runtime.settings,
        "CHECKPOINT_DB_PATH",
        str(tmp_path / "checkpoints.sqlite"),
    )

    with TestClient(app) as client:
        project_id = _create_project(client, "Review Fail API Test")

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
    assert state["writer_called"] is False
    assert not (tmp_path / "generated_projects").exists()


def test_api_approval_returns_409_when_no_pending_approval_with_sqlite_saver(
    monkeypatch,
    tmp_path,
):
    _setup_api_mocks(monkeypatch)
    checkpoint_db = tmp_path / "checkpoints.sqlite"
    monkeypatch.setattr(runtime.settings, "CHECKPOINT_DB_PATH", str(checkpoint_db))

    with TestClient(app) as client:
        # 1. Projet jamais généré -> 409
        never_id = _create_project(client, "Never Generated Project")
        resp_never = client.post(
            f"/projects/{never_id}/approval",
            json={"approved": True, "feedback": "Go"},
        )
        assert resp_never.status_code == 409
        assert "/generate" in resp_never.json()["detail"]

        # 2. Projet rejeté -> nouvel appel /approval => 409 avec mention /generate
        rejected_id = _create_project(client, "Rejected Project")
        gen_rej = client.post(
            f"/projects/{rejected_id}/generate",
            json={"prompt": "Create a task manager web application with REST API"},
        )
        assert gen_rej.status_code == 200
        assert gen_rej.json()["status"] == "waiting_for_approval"

        rej_resp = client.post(
            f"/projects/{rejected_id}/approval",
            json={"approved": False, "feedback": "No"},
        )
        assert rej_resp.status_code == 200
        assert rej_resp.json()["status"] == "rejected"

        resp_after_reject = client.post(
            f"/projects/{rejected_id}/approval",
            json={"approved": True, "feedback": "Retry"},
        )
        assert resp_after_reject.status_code == 409
        detail_rej = resp_after_reject.json()["detail"]
        assert "rejected" in detail_rej.lower()
        assert "/generate" in detail_rej

        # 3. Projet terminé -> nouvel appel /approval => 409 avec mention /generate
        done_id = _create_project(client, "Completed Project")
        gen_done = client.post(
            f"/projects/{done_id}/generate",
            json={"prompt": "Create a task manager web application with REST API"},
        )
        assert gen_done.status_code == 200

        ok_resp = client.post(
            f"/projects/{done_id}/approval",
            json={"approved": True, "feedback": "Ship it"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["generation_status"] == "completed"

        resp_after_done = client.post(
            f"/projects/{done_id}/approval",
            json={"approved": True, "feedback": "Again"},
        )
        assert resp_after_done.status_code == 409
        detail_done = resp_after_done.json()["detail"]
        assert "completed" in detail_done.lower()
        assert "/generate" in detail_done

    assert checkpoint_db.is_file()


def test_api_approval_returns_409_on_invalid_approval_decision(monkeypatch, tmp_path):
    _setup_api_mocks(monkeypatch, architecture_review_status="FAIL")
    monkeypatch.setattr(
        runtime.settings,
        "CHECKPOINT_DB_PATH",
        str(tmp_path / "checkpoints.sqlite"),
    )

    with TestClient(app) as client:
        project_id = _create_project(client, "Invalid Approval Decision Test")

        gen_resp = client.post(
            f"/projects/{project_id}/generate",
            json={"prompt": "Create a task manager web application with REST API"},
        )
        assert gen_resp.status_code == 200
        assert gen_resp.json()["status"] == "waiting_for_approval"

        # Case A: approve an unpassed architecture without modifications -> 409
        fail_approve = client.post(
            f"/projects/{project_id}/approval",
            json={"approved": True, "feedback": "Force approve"},
        )
        assert fail_approve.status_code == 409
        assert "must pass review before approval" in fail_approve.json()["detail"]

        # Case B: attempt to change frontend framework in modified architecture -> 409
        bad_arch = {
            "project_name": "Task App",
            "overview": "Simple task manager",
            "frontend": {"framework": "vue", "components": ["TaskList"]},
            "backend": {"framework": "fastapi", "modules": ["Tasks"]},
            "database": {"technology": "SQLite", "models": ["Task"]},
            "api_endpoints": ["/tasks"],
            "project_structure": ["frontend/", "backend/"],
            "implementation_plan": ["Build API"],
            "assumptions": [],
        }
        framework_change = client.post(
            f"/projects/{project_id}/approval",
            json={
                "approved": True,
                "feedback": "Switch framework",
                "architecture": bad_arch,
            },
        )
        assert framework_change.status_code == 409
        assert "Frontend framework cannot be changed" in framework_change.json()["detail"]

        # Case C: after invalid approval attempts, the pending interrupt is still usable (e.g. reject)
        reject_resp = client.post(
            f"/projects/{project_id}/approval",
            json={"approved": False, "feedback": "Reject after invalid attempt"},
        )
        assert reject_resp.status_code == 200
        assert reject_resp.json()["status"] == "rejected"


def test_api_approval_returns_500_with_generation_failed_when_frontend_fails(
    monkeypatch,
    tmp_path,
):
    async def failing_frontend(requirements, architecture, frontend_framework):
        raise FrontendGenerationTruncatedError(
            "Frontend generation output was truncated (done_reason='length')."
        )

    state = _setup_api_mocks(monkeypatch, frontend_fn=failing_frontend)
    monkeypatch.setattr(
        runtime.settings,
        "CHECKPOINT_DB_PATH",
        str(tmp_path / "checkpoints.sqlite"),
    )

    with TestClient(app) as client:
        project_id = _create_project(client, "Frontend Fail API Test")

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
        assert approval_resp.status_code == 500
        data = approval_resp.json()
        assert data["generation_status"] == "generation_failed"
        assert any("truncated" in err.lower() for err in data["errors"])
        assert "pending approval" not in data["detail"].lower()
        assert "generation failed" in data["detail"].lower()
        assert state["writer_called"] is False

        # Calling /approval again now gives 409 (no longer pending, ended with generation_failed)
        retry_approval = client.post(
            f"/projects/{project_id}/approval",
            json={"approved": True, "feedback": "Again"},
        )
        assert retry_approval.status_code == 409
        assert "generation_failed" in retry_approval.json()["detail"]
        assert "/generate" in retry_approval.json()["detail"]


def test_api_approval_returns_502_and_logs_traceback_on_httpx_error(
    monkeypatch,
    tmp_path,
    caplog,
):
    async def unreachable_frontend(requirements, architecture, frontend_framework):
        raise httpx.ConnectError("Connection refused to Ollama")

    _setup_api_mocks(monkeypatch, frontend_fn=unreachable_frontend)
    monkeypatch.setattr(
        runtime.settings,
        "CHECKPOINT_DB_PATH",
        str(tmp_path / "checkpoints.sqlite"),
    )

    with TestClient(app) as client:
        project_id = _create_project(client, "HTTPX Error API Test")

        gen_resp = client.post(
            f"/projects/{project_id}/generate",
            json={"prompt": "Create a task manager web application with REST API"},
        )
        assert gen_resp.status_code == 200

        with caplog.at_level(logging.ERROR, logger="app.api.workflow"):
            approval_resp = client.post(
                f"/projects/{project_id}/approval",
                json={"approved": True, "feedback": "Proceed"},
            )

    assert approval_resp.status_code == 502
    detail = approval_resp.json()["detail"]
    assert "AI service error" in detail
    assert "pending approval" not in detail.lower()
    assert any(
        record.name == "app.api.workflow" and record.exc_info is not None
        for record in caplog.records
    )


def test_api_approval_returns_500_and_logs_traceback_on_unexpected_exception(
    monkeypatch,
    tmp_path,
    caplog,
):
    async def crashing_backend(requirements, architecture, backend_framework):
        raise RuntimeError("Unexpected backend runtime crash")

    _setup_api_mocks(monkeypatch, backend_fn=crashing_backend)
    monkeypatch.setattr(
        runtime.settings,
        "CHECKPOINT_DB_PATH",
        str(tmp_path / "checkpoints.sqlite"),
    )

    with TestClient(app) as client:
        project_id = _create_project(client, "Unexpected Error API Test")

        gen_resp = client.post(
            f"/projects/{project_id}/generate",
            json={"prompt": "Create a task manager web application with REST API"},
        )
        assert gen_resp.status_code == 200

        with caplog.at_level(logging.ERROR, logger="app.api.workflow"):
            approval_resp = client.post(
                f"/projects/{project_id}/approval",
                json={"approved": True, "feedback": "Proceed"},
            )

    assert approval_resp.status_code == 500
    detail = approval_resp.json()["detail"]
    assert "Project generation failed" in detail
    assert "pending approval" not in detail.lower()
    assert any(
        record.name == "app.api.workflow" and record.exc_info is not None
        for record in caplog.records
    )

