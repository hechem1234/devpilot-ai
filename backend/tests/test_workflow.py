
import pytest

import app.graph.workflow as workflow


def fake_architecture(frontend, backend):
    return {
        "project_name": "E-commerce Platform",
        "overview": "Online shopping application",
        "frontend": {
            "framework": frontend,
            "components": ["Navbar", "ProductList", "Cart"]
        },
        "backend": {
            "framework": backend,
            "modules": ["Authentication", "Products", "Orders"]
        },
        "database": {
            "technology": "SQLite",
            "models": ["User", "Product", "Order"]
        },
        "api_endpoints": ["/products", "/orders"],
        "project_structure": ["frontend/", "backend/"],
        "implementation_plan": ["Build frontend", "Build backend"],
        "assumptions": []
    }



def mock_agents(monkeypatch):

    async def fake_analysis(prompt):
        return "E-commerce website requirements"

    async def fake_design(requirements, frontend_framework, backend_framework):
        return fake_architecture(
            frontend_framework,
            backend_framework
        )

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

    async def fake_correct_architecture(
        requirements,
        architecture,
        review,
        frontend_framework,
        backend_framework
    ):
        return architecture

    async def fake_frontend(requirements, architecture, frontend_framework):
        return "// Fake React frontend code"

    async def fake_backend(requirements, architecture, backend_framework):
        return "# Fake FastAPI backend code"

    async def fake_review(code, requirements, architecture, application_part):
        return (
            "STATUS: PASS\n"
            "ISSUES:\n- None\n"
            "SUGGESTIONS:\n- None"
        )

    def fake_save(project_id, frontend_code, backend_code):
        return {
            "project_directory": f"fake_project_{project_id}",
            "frontend_file": "frontend/src/App.jsx",
            "backend_file": "backend/main.py"
        }

    monkeypatch.setattr(workflow, "analyze_requirements", fake_analysis)
    monkeypatch.setattr(workflow, "design_architecture", fake_design)

    monkeypatch.setattr(workflow, "generate_frontend", fake_frontend)
    monkeypatch.setattr(workflow, "generate_backend_project", fake_backend)

    monkeypatch.setattr(workflow, "review_code", fake_review)
    monkeypatch.setattr(workflow, "save_generated_code", fake_save)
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

@pytest.mark.asyncio
async def test_workflow_waits_for_approval(monkeypatch):

    mock_agents(monkeypatch)

    config = {
        "configurable": {
            "thread_id": "approval-test-1"
        }
    }

    result = await workflow.devpilot_graph.ainvoke(
        {
            "project_id": 1,
            "user_prompt": "Create an e-commerce website",
            "frontend_framework": "react",
            "backend_framework": "fastapi"
        },
        config=config
    )

    assert "__interrupt__" in result

    interruption = result["__interrupt__"][0]

    assert interruption.value["type"] == "architecture_approval"
    assert interruption.value["architecture"]["frontend"]["framework"] == "react"


@pytest.mark.asyncio
async def test_workflow_approval(monkeypatch):

    mock_agents(monkeypatch)

    config = {
        "configurable": {
            "thread_id": "approval-test-2"
        }
    }

    await workflow.devpilot_graph.ainvoke(
        {
            "project_id": 1,
            "user_prompt": "Create an e-commerce website",
            "frontend_framework": "react",
            "backend_framework": "fastapi"
        },
        config=config
    )

    from langgraph.types import Command

    result = await workflow.devpilot_graph.ainvoke(
        Command(
            resume={
                "approved": True,
                "feedback": "Architecture approved"
            }
        ),
        config=config
    )

    assert result["approval_status"] == "approved"
    assert result["approval_feedback"] == "Architecture approved"


@pytest.mark.asyncio
async def test_workflow_rejection(monkeypatch):

    mock_agents(monkeypatch)

    config = {
        "configurable": {
            "thread_id": "approval-test-3"
        }
    }

    await workflow.devpilot_graph.ainvoke(
        {
            "project_id": 1,
            "user_prompt": "Create an e-commerce website",
            "frontend_framework": "react",
            "backend_framework": "fastapi"
        },
        config=config
    )

    from langgraph.types import Command

    result = await workflow.devpilot_graph.ainvoke(
        Command(
            resume={
                "approved": False,
                "feedback": "Please simplify the architecture"
            }
        ),
        config=config
    )

    assert result["approval_status"] == "rejected"
    assert result["approval_feedback"] == "Please simplify the architecture"


@pytest.mark.asyncio
async def test_workflow_rejects_empty_prompt():

    with pytest.raises(ValueError):

        await workflow.devpilot_graph.ainvoke(
            {
                "project_id": 1,
                "user_prompt": "",
                "frontend_framework": "react",
                "backend_framework": "fastapi"
            },
            config={
                "configurable": {
                    "thread_id": "approval-test-4"
                }
            }
        )

@pytest.mark.asyncio
async def test_modified_architecture_is_reviewed_again(monkeypatch):

    mock_agents(monkeypatch)

    review_calls = []

    async def tracking_architecture_review(
        requirements,
        architecture,
        frontend_framework,
        backend_framework
    ):
        review_calls.append(architecture.copy())

        return {
            "status": "PASS",
            "issues": [],
            "corrections": [],
            "review_summary": "Architecture is valid."
        }

    monkeypatch.setattr(
        workflow,
        "review_architecture",
        tracking_architecture_review
    )

    config = {
        "configurable": {
            "thread_id": "modified-architecture-test"
        }
    }

    # 1. Start workflow and wait for approval.
    result = await workflow.devpilot_graph.ainvoke(
        {
            "project_id": 10,
            "user_prompt": "Create an e-commerce website",
            "frontend_framework": "react",
            "backend_framework": "fastapi"
        },
        config=config
    )

    assert "__interrupt__" in result
    assert len(review_calls) == 1

    # 2. Modify the architecture.
    modified_architecture = fake_architecture(
        "react",
        "fastapi"
    )

    modified_architecture["overview"] = (
        "Modified e-commerce architecture"
    )

    # 3. Submit the modified architecture.
    from langgraph.types import Command

    result = await workflow.devpilot_graph.ainvoke(
        Command(
            resume={
                "approved": True,
                "feedback": "I modified the architecture",
                "architecture": modified_architecture
            }
        ),
        config=config
    )

    # 4. The reviewer must run again.
    assert len(review_calls) == 2

    assert (
        review_calls[1]["overview"]
        == "Modified e-commerce architecture"
    )

    # 5. The user must receive another approval interruption.
    assert "__interrupt__" in result

@pytest.mark.asyncio
async def test_modified_architecture_fails_review(monkeypatch):

    mock_agents(monkeypatch)

    review_calls = []

    async def conditional_architecture_review(
        requirements,
        architecture,
        frontend_framework,
        backend_framework
    ):
        review_calls.append(architecture.copy())

        if architecture["overview"] == "Invalid modified architecture":
            return {
                "status": "FAIL",
                "issues": ["Missing authentication module"],
                "corrections": ["Add authentication"],
                "review_summary": "Architecture has security issues."
            }

        return {
            "status": "PASS",
            "issues": [],
            "corrections": [],
            "review_summary": "Architecture is valid."
        }

    monkeypatch.setattr(
        workflow,
        "review_architecture",
        conditional_architecture_review
    )

    config = {
        "configurable": {
            "thread_id": "modified-architecture-fail-test"
        }
    }

    # Start workflow.
    result = await workflow.devpilot_graph.ainvoke(
        {
            "project_id": 20,
            "user_prompt": "Create an e-commerce website",
            "frontend_framework": "react",
            "backend_framework": "fastapi"
        },
        config=config
    )

    assert "__interrupt__" in result

    # Modify architecture with an invalid design.
    modified_architecture = fake_architecture(
        "react",
        "fastapi"
    )

    modified_architecture["overview"] = (
        "Invalid modified architecture"
    )

    from langgraph.types import Command

    result = await workflow.devpilot_graph.ainvoke(
        Command(
            resume={
                "approved": True,
                "feedback": "Please review my changes",
                "architecture": modified_architecture
            }
        ),
        config=config
    )

    # Reviewer must have been called twice.
    assert len(review_calls) == 2

    # Workflow must return to human approval.
    assert "__interrupt__" in result

    interruption = result["__interrupt__"][0]

    assert interruption.value["review_status"] == "FAIL"

    assert "Missing authentication module" in (
        interruption.value["issues"]
    )

@pytest.mark.asyncio
async def test_initial_architecture_is_corrected_automatically(monkeypatch):

    mock_agents(monkeypatch)

    review_calls = []
    correction_calls = []

    async def conditional_review(
        requirements,
        architecture,
        frontend_framework,
        backend_framework
    ):
        review_calls.append(architecture.copy())

        if len(review_calls) == 1:
            return {
                "status": "FAIL",
                "issues": ["Missing authentication"],
                "corrections": ["Add authentication module"],
                "review_summary": "Authentication is missing."
            }

        return {
            "status": "PASS",
            "issues": [],
            "corrections": [],
            "review_summary": "Corrected architecture is valid."
        }

    async def tracking_correction(
        requirements,
        architecture,
        review,
        frontend_framework,
        backend_framework
    ):
        correction_calls.append(review)

        corrected = architecture.copy()
        corrected["backend"] = architecture["backend"].copy()
        corrected["backend"]["modules"] = (
            architecture["backend"]["modules"] + ["Authentication"]
        )

        return corrected

    monkeypatch.setattr(
        workflow,
        "review_architecture",
        conditional_review
    )

    monkeypatch.setattr(
        workflow,
        "correct_architecture",
        tracking_correction
    )

    config = {
        "configurable": {
            "thread_id": "initial-architecture-correction-test"
        }
    }

    result = await workflow.devpilot_graph.ainvoke(
        {
            "project_id": 30,
            "user_prompt": "Create an e-commerce website",
            "frontend_framework": "react",
            "backend_framework": "fastapi"
        },
        config=config
    )

    assert len(review_calls) == 2
    assert len(correction_calls) == 1

    assert (
        "Authentication"
        in review_calls[1]["backend"]["modules"]
    )

    assert "__interrupt__" in result

    interruption = result["__interrupt__"][0]

    assert interruption.value["review_status"] == "PASS"
