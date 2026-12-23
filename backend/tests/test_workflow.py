
import pytest

import app.graph.workflow as workflow
from app.agents.frontend_developer import (
    FrontendGenerationError,
    FrontendGenerationTruncatedError,
)
from app.agents.reviewer import parse_code_review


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
    assert result["generation_status"] == "completed"
    assert result["errors"] == []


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


def test_parse_code_review_with_preamble_case_markdown_and_bullets():
    review_text = (
        "Here is the result of my code review:\n\n"
        "**Status**: `pass`\n\n"
        "**issues:**\n"
        "* None\n\n"
        "suggestions:\n"
        "- Add docstrings"
    )

    parsed = parse_code_review(review_text)

    assert parsed["status"] == "PASS"
    assert parsed["passed"] is True
    assert parsed["issues"] == []


def test_parse_code_review_fail_extracts_dash_and_star_bullets():
    review_text = (
        "### **STATUS:** **fail**\n\n"
        "ISSUES:\n"
        "- Missing input validation\n"
        "* SQL query is vulnerable\n\n"
        "SUGGESTIONS:\n"
        "- Use Pydantic"
    )

    parsed = parse_code_review(review_text)

    assert parsed["status"] == "FAIL"
    assert parsed["passed"] is False
    assert parsed["issues"] == [
        "Missing input validation",
        "SQL query is vulnerable",
    ]


@pytest.mark.parametrize(
    "raw_output",
    [
        "",
        "   \n\t",
        None,
        123,
        "Everything looks solid, ready to ship.",
        "STATUS: PASS or FAIL\nISSUES:\n- None",
        "STATUS: MAYBE\nISSUES:\n- None",
        "STATUS: PASS\nSTATUS: FAIL\nISSUES:\n- None",
        "STATUS: PASS\nSTATUS: PASS\nISSUES:\n- None",
        "STATUS: PASS\nSUGGESTIONS:\n- None",
    ],
)
def test_parse_code_review_blocks_invalid_outputs(raw_output):
    parsed = parse_code_review(raw_output)

    assert parsed["status"] == "INVALID"
    assert parsed["passed"] is False
    assert parsed["issues"]


def test_parse_code_review_pass_without_issues_section_relaxed():
    parsed = parse_code_review(
        "STATUS: PASS\nSUGGESTIONS:\n- None",
        require_issues_section_for_pass=False,
    )

    assert parsed["status"] == "PASS"
    assert parsed["passed"] is True
    assert parsed["issues"] == []


def test_parse_code_review_pass_with_issues_blocks_by_default():
    review_text = (
        "STATUS: PASS\n\n"
        "ISSUES:\n"
        "- Unhandled exception in router\n"
    )

    blocked = parse_code_review(review_text)
    assert blocked["status"] == "FAIL"
    assert blocked["passed"] is False
    assert blocked["issues"] == ["Unhandled exception in router"]

    relaxed = parse_code_review(review_text, block_pass_with_issues=False)
    assert relaxed["status"] == "PASS"
    assert relaxed["passed"] is True


def test_parse_code_review_ignores_status_inside_issue_text():
    fail_review = (
        "STATUS: FAIL\n\n"
        "ISSUES:\n"
        "- Endpoint omits STATUS: FAIL validation\n"
        "* STATUS: PASS returned on error\n"
    )

    parsed_fail = parse_code_review(fail_review)
    assert parsed_fail["status"] == "FAIL"
    assert parsed_fail["passed"] is False
    assert parsed_fail["issues"] == [
        "Endpoint omits STATUS: FAIL validation",
        "STATUS: PASS returned on error",
    ]

    pass_review = (
        "STATUS: PASS\n\n"
        "ISSUES:\n"
        "- Log contains STATUS: FAIL warning\n"
    )
    parsed_pass = parse_code_review(pass_review, block_pass_with_issues=False)
    assert parsed_pass["status"] == "PASS"
    assert parsed_pass["passed"] is True
    assert parsed_pass["issues"] == ["Log contains STATUS: FAIL warning"]


async def _run_approved_workflow(project_id: int, thread_id: str) -> dict:
    from langgraph.types import Command

    config = {"configurable": {"thread_id": thread_id}}

    await workflow.devpilot_graph.ainvoke(
        {
            "project_id": project_id,
            "user_prompt": "Create an e-commerce website",
            "frontend_framework": "react",
            "backend_framework": "fastapi",
        },
        config=config,
    )

    return await workflow.devpilot_graph.ainvoke(
        Command(
            resume={
                "approved": True,
                "feedback": "Approved",
            }
        ),
        config=config,
    )


@pytest.mark.asyncio
async def test_workflow_writes_files_when_reviews_pass(monkeypatch, tmp_path):
    mock_agents(monkeypatch)

    async def fake_frontend(requirements, architecture, frontend_framework):
        return {
            "package.json": '{"name": "shop-frontend"}',
            "src/App.jsx": "export default function App() { return <main>Shop</main>; }",
        }

    async def fake_backend(requirements, architecture, backend_framework):
        return {
            "requirements.txt": "fastapi\nuvicorn",
            "app/main.py": "from fastapi import FastAPI\napp = FastAPI()",
        }

    from app.services.project_writer import save_generated_code

    monkeypatch.setattr(workflow, "generate_frontend", fake_frontend)
    monkeypatch.setattr(workflow, "generate_backend_project", fake_backend)
    monkeypatch.setattr(workflow, "save_generated_code", save_generated_code)

    result = await _run_approved_workflow(
        project_id=101,
        thread_id="review-pass-writes-files",
    )

    assert result["generation_status"] == "completed"
    assert result["errors"] == []

    project_dir = tmp_path / "generated_projects" / "project_101"
    assert (project_dir / "frontend" / "src" / "App.jsx").is_file()
    assert (project_dir / "backend" / "app" / "main.py").is_file()


@pytest.mark.asyncio
async def test_workflow_blocks_on_frontend_review_fail(monkeypatch, tmp_path):
    mock_agents(monkeypatch)

    backend_called = False
    writer_called = False

    async def tracking_backend(requirements, architecture, backend_framework):
        nonlocal backend_called
        backend_called = True
        return {"app/main.py": "from fastapi import FastAPI\napp = FastAPI()"}

    async def failing_frontend_review(code, requirements, architecture, application_part):
        if application_part == "frontend":
            return (
                "STATUS: FAIL\n\n"
                "ISSUES:\n"
                "- Missing checkout component\n"
                "* Broken API base URL\n\n"
                "SUGGESTIONS:\n"
                "- Add validation"
            )
        return "STATUS: PASS\nISSUES:\n- None\nSUGGESTIONS:\n- None"

    def tracking_save(project_id, frontend_code, backend_code):
        nonlocal writer_called
        writer_called = True
        return {}

    monkeypatch.setattr(workflow, "generate_backend_project", tracking_backend)
    monkeypatch.setattr(workflow, "review_code", failing_frontend_review)
    monkeypatch.setattr(workflow, "save_generated_code", tracking_save)

    result = await _run_approved_workflow(
        project_id=102,
        thread_id="frontend-review-fail",
    )

    assert backend_called is False
    assert writer_called is False
    assert result["generation_status"] == "review_failed"
    assert result.get("generated_files") is None
    assert any("Missing checkout component" in err for err in result["errors"])
    assert any("Broken API base URL" in err for err in result["errors"])
    assert not (tmp_path / "generated_projects").exists()


@pytest.mark.asyncio
async def test_workflow_blocks_on_backend_review_fail(monkeypatch, tmp_path):
    mock_agents(monkeypatch)

    writer_called = False

    async def failing_backend_review(code, requirements, architecture, application_part):
        if application_part == "backend":
            return (
                "STATUS: FAIL\n\n"
                "ISSUES:\n"
                "- SQL injection vulnerability in orders router\n\n"
                "SUGGESTIONS:\n"
                "- Use parameterized queries"
            )
        return "STATUS: PASS\nISSUES:\n- None\nSUGGESTIONS:\n- None"

    def tracking_save(project_id, frontend_code, backend_code):
        nonlocal writer_called
        writer_called = True
        return {}

    monkeypatch.setattr(workflow, "review_code", failing_backend_review)
    monkeypatch.setattr(workflow, "save_generated_code", tracking_save)

    result = await _run_approved_workflow(
        project_id=103,
        thread_id="backend-review-fail",
    )

    assert writer_called is False
    assert result["generation_status"] == "review_failed"
    assert result.get("generated_files") is None
    assert any(
        "SQL injection vulnerability in orders router" in err
        for err in result["errors"]
    )
    assert not (tmp_path / "generated_projects").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_part", ["frontend", "backend"])
@pytest.mark.parametrize(
    "unreadable_review",
    [
        "Looks okay to me!",
        "STATUS: PASS or FAIL\nISSUES:\n- None",
        "STATUS: PASS\nSUGGESTIONS:\n- None",
    ],
)
async def test_workflow_blocks_on_unreadable_review_output(
    monkeypatch,
    tmp_path,
    failing_part,
    unreadable_review,
):
    mock_agents(monkeypatch)

    writer_called = False

    async def unreadable_code_review(code, requirements, architecture, application_part):
        if application_part == failing_part:
            return unreadable_review
        return "STATUS: PASS\nISSUES:\n- None\nSUGGESTIONS:\n- None"

    def tracking_save(project_id, frontend_code, backend_code):
        nonlocal writer_called
        writer_called = True
        return {}

    monkeypatch.setattr(workflow, "review_code", unreadable_code_review)
    monkeypatch.setattr(workflow, "save_generated_code", tracking_save)

    result = await _run_approved_workflow(
        project_id=104,
        thread_id=f"unreadable-{failing_part}-{abs(hash(unreadable_review))}",
    )

    assert writer_called is False
    assert result["generation_status"] == "review_failed"
    assert result.get("generated_files") is None
    assert result["errors"]
    assert not (tmp_path / "generated_projects").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: FrontendGenerationTruncatedError(
            "Frontend generation output was truncated (done_reason='length')."
        ),
        lambda: FrontendGenerationError(
            "Frontend generation did not return valid JSON."
        ),
        lambda: ValueError("Invalid frontend file path: ../escape.js"),
    ],
)
async def test_workflow_sets_generation_failed_when_frontend_fails(
    monkeypatch,
    tmp_path,
    exc_factory,
):
    mock_agents(monkeypatch)

    backend_called = False
    review_called = False
    writer_called = False

    async def failing_frontend(requirements, architecture, frontend_framework):
        raise exc_factory()

    async def tracking_backend(requirements, architecture, backend_framework):
        nonlocal backend_called
        backend_called = True
        return {}

    async def tracking_review(code, requirements, architecture, application_part):
        nonlocal review_called
        review_called = True
        return "STATUS: PASS\nISSUES:\n- None\nSUGGESTIONS:\n- None"

    def tracking_save(project_id, frontend_code, backend_code):
        nonlocal writer_called
        writer_called = True
        return {}

    monkeypatch.setattr(workflow, "generate_frontend", failing_frontend)
    monkeypatch.setattr(workflow, "generate_backend_project", tracking_backend)
    monkeypatch.setattr(workflow, "review_code", tracking_review)
    monkeypatch.setattr(workflow, "save_generated_code", tracking_save)

    result = await _run_approved_workflow(
        project_id=105,
        thread_id=f"frontend-gen-fail-{abs(hash(str(exc_factory())))}",
    )

    assert backend_called is False
    assert review_called is False
    assert writer_called is False
    assert result["generation_status"] == "generation_failed"
    assert result.get("generated_files") is None
    assert len(result["errors"]) == 1
    assert result["errors"][0].startswith("[frontend]")
    assert not (tmp_path / "generated_projects").exists()
