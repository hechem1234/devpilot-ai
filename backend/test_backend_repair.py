import pytest
from unittest.mock import AsyncMock

from app.agents import backend_developer


@pytest.mark.asyncio
async def test_repair_prompt_contains_previous_files(monkeypatch):
    captured_prompt = {}

    async def fake_generate(prompt, num_predict):
        captured_prompt["prompt"] = prompt
        return "from app.database import Base\n"

    monkeypatch.setattr(
        backend_developer.ollama_client,
        "generate",
        fake_generate,
    )

    previous_files = {
        "app/database.py": "Base = declarative_base()"
    }

    await backend_developer.repair_backend_file(
        file_path="app/models/task.py",
        content="class Task:\n    pass",
        error="Invalid model",
        requirements="Task management API",
        architecture={},
        backend_framework="FastAPI",
        generated_files=previous_files,
    )

    prompt = captured_prompt["prompt"]

    assert "app/database.py" in prompt
    assert "Base = declarative_base()" in prompt
    assert "PREVIOUSLY GENERATED FILES" in prompt


@pytest.mark.asyncio
async def test_repair_prompt_has_no_stale_base_instruction(monkeypatch):
    captured_prompt = {}

    async def fake_generate(prompt, num_predict):
        captured_prompt["prompt"] = prompt
        return "from fastapi import FastAPI\n"

    monkeypatch.setattr(
        backend_developer.ollama_client,
        "generate",
        fake_generate,
    )

    await backend_developer.repair_backend_file(
        file_path="app/main.py",
        content="",
        error="Invalid main file",
        requirements="Task management API",
        architecture={},
        backend_framework="FastAPI",
    )

    prompt = captured_prompt["prompt"]

    assert "Your corrected code MUST NOT contain declarative_base()" not in prompt
    assert "The previous code was rejected because it created its own Base." not in prompt
@pytest.mark.asyncio
async def test_repair_removes_declarative_base(monkeypatch):
    async def fake_generate(prompt, num_predict):
        return """
from sqlalchemy.orm import declarative_base
from sqlalchemy import Column, Integer

Base = declarative_base()

class Task(Base):
    id = Column(Integer, primary_key=True)
"""

    monkeypatch.setattr(
        backend_developer.ollama_client,
        "generate",
        fake_generate,
    )

    repaired = await backend_developer.repair_backend_file(
        file_path="app/models/task.py",
        content="invalid code",
        error="Incorrect Base definition",
        requirements="Task management API",
        architecture={},
        backend_framework="FastAPI",
    )

    assert "declarative_base" not in repaired
    assert "Base = declarative_base()" not in repaired
    assert "from app.database import Base" in repaired
    assert "class Task(Base)" in repaired
    assert "Column" in repaired
    assert "Integer" in repaired
@pytest.mark.asyncio
async def test_repair_removes_redundant_base_assignment(monkeypatch):
    async def fake_generate(prompt, num_predict):
        return """
from app.database import Base
from sqlalchemy import Column, Integer

Base = Base

class Task(Base):
    id = Column(Integer, primary_key=True)
"""

    monkeypatch.setattr(
        backend_developer.ollama_client,
        "generate",
        fake_generate,
    )

    repaired = await backend_developer.repair_backend_file(
        file_path="app/models/task.py",
        content="invalid code",
        error="Redundant Base assignment",
        requirements="Task management API",
        architecture={},
        backend_framework="FastAPI",
    )

    assert "Base = Base" not in repaired
    assert "from app.database import Base" in repaired
    assert "class Task(Base)" in repaired
@pytest.mark.asyncio
async def test_repair_schema_respects_pydantic_responsibility(monkeypatch):
    captured_prompt = {}

    async def fake_generate(prompt, num_predict):
        captured_prompt["prompt"] = prompt

        return """
from pydantic import BaseModel, ConfigDict
from typing import Optional

class TaskCreate(BaseModel):
    title: str
    description: Optional[str] = None

class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: Optional[str] = None
"""

    monkeypatch.setattr(
        backend_developer.ollama_client,
        "generate",
        fake_generate,
    )

    repaired = await backend_developer.repair_backend_file(
        file_path="app/schemas/task.py",
        content="invalid schema",
        error="Invalid Pydantic schema",
        requirements="Task management API",
        architecture={},
        backend_framework="FastAPI",
    )

    prompt = captured_prompt["prompt"]

    assert "PYDANTIC SCHEMAS ONLY" in prompt
    assert "Do not use SQLAlchemy Column in schemas." in prompt

    assert "from pydantic import BaseModel, ConfigDict" in repaired
    assert "class TaskCreate(BaseModel)" in repaired
    assert "class TaskResponse(BaseModel)" in repaired

    assert "from sqlalchemy" not in repaired
    assert "from fastapi" not in repaired

    backend_developer.validate_backend_file(
        "app/schemas/task.py",
        repaired,
    )
@pytest.mark.asyncio
async def test_repair_router_respects_api_routes_responsibility(monkeypatch):
    captured_prompt = {}

    async def fake_generate(prompt, num_predict):
        captured_prompt["prompt"] = prompt

        return """
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.task import Task
from app.schemas.task import TaskCreate, TaskResponse

router = APIRouter(prefix="/tasks", tags=["Tasks"])


@router.post("/", response_model=TaskResponse)
def create_task(task: TaskCreate, db: Session = Depends(get_db)):
    db_task = Task(**task.model_dump())
    db.add(db_task)
    db.commit()
    db.refresh(db_task)
    return db_task


@router.get("/{task_id}", response_model=TaskResponse)
def get_task(task_id: int, db: Session = Depends(get_db)):
    task = db.query(Task).filter(Task.id == task_id).first()

    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")

    return task
"""

    monkeypatch.setattr(
        backend_developer.ollama_client,
        "generate",
        fake_generate,
    )

    repaired = await backend_developer.repair_backend_file(
        file_path="app/routers/tasks.py",
        content="invalid router",
        error="Invalid API router",
        requirements="Task management API",
        architecture={},
        backend_framework="FastAPI",
    )

    prompt = captured_prompt["prompt"]

    assert "API ROUTES ONLY" in prompt
    assert "Create an APIRouter." in prompt
    assert "Use Depends(get_db)" in prompt

    assert "router = APIRouter(" in repaired
    assert "def create_task(" in repaired
    assert "def get_task(" in repaired

    assert "from app.database import get_db" in repaired
    assert "from app.models.task import Task" in repaired
    assert "from app.schemas.task import TaskCreate, TaskResponse" in repaired

    assert "FastAPI()" not in repaired
    assert "declarative_base()" not in repaired

    backend_developer.validate_backend_file(
        "app/routers/tasks.py",
        repaired,
    )
@pytest.mark.asyncio
async def test_repair_main_respects_application_entry_point(monkeypatch):
    captured_prompt = {}

    async def fake_generate(prompt, num_predict):
        captured_prompt["prompt"] = prompt

        return """
from fastapi import FastAPI

from app.database import Base, engine
from app.routers.tasks import router as tasks_router

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Task Management API")

app.include_router(tasks_router)
"""

    monkeypatch.setattr(
        backend_developer.ollama_client,
        "generate",
        fake_generate,
    )

    repaired = await backend_developer.repair_backend_file(
        file_path="app/main.py",
        content="invalid main file",
        error="Invalid FastAPI application entry point",
        requirements="Task management API",
        architecture={},
        backend_framework="FastAPI",
    )

    prompt = captured_prompt["prompt"]

    assert "FASTAPI APPLICATION ENTRY POINT ONLY" in prompt
    assert "Create exactly one FastAPI application." in prompt
    assert "Import and register existing API routers." in prompt

    assert "app = FastAPI(" in repaired
    assert "app.include_router(tasks_router)" in repaired
    assert "Base.metadata.create_all(bind=engine)" in repaired

    assert "declarative_base()" not in repaired
    assert "class Task(" not in repaired
    assert "class TaskCreate(" not in repaired
    assert "SessionLocal =" not in repaired

    backend_developer.validate_backend_file(
        "app/main.py",
        repaired,
    )