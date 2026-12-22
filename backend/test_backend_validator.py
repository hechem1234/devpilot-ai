import asyncio
import pytest

from app.agents import backend_developer
from app.agents.backend_developer import (
    repair_backend_file,
    validate_backend_file,
)
# Test 1: Invalid model (creates its own Base)
invalid_model = """
from sqlalchemy.ext.declarative import declarative_base
Base = declarative_base()

class Task(Base):
    pass
"""

# Test 2: Valid model
valid_model = """
from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True)
    title = Column(String)
    creation_date = Column(DateTime, default=datetime.utcnow)
"""

try:
    validate_backend_file("app/models/task.py", invalid_model)
    print("ERROR: Invalid model was accepted!")
except ValueError as exc:
    print("PASS: Invalid model rejected.")
    print("Reason:", exc)

try:
    validate_backend_file("app/models/task.py", valid_model)
    print("PASS: Valid model accepted.")
except ValueError as exc:
    print("ERROR: Valid model rejected:", exc)



@pytest.mark.asyncio
async def test_repair(monkeypatch):
    invalid_code = """
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

class Task(Base):
    __tablename__ = "tasks"
"""

    async def fake_generate(prompt, format=None, num_predict=2048):
        return """
from sqlalchemy import Column, Integer, String
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True)
    title = Column(String)
"""

    monkeypatch.setattr(
        backend_developer.ollama_client,
        "generate",
        fake_generate,
    )

    repaired_code = None

    try:
        validate_backend_file("app/models/task.py", invalid_code)
    except ValueError as exc:
        print("\nOriginal error:", exc)

        repaired_code = await repair_backend_file(
            file_path="app/models/task.py",
            content=invalid_code,
            error=str(exc),
            requirements="Create a Task model with id, title, description, status and creation_date.",
            architecture={
                "database": "SQLite",
                "orm": "SQLAlchemy",
                "backend": "FastAPI",
            },
            backend_framework="fastapi",
        )

        print("\n========== REPAIRED MODEL ==========\n")
        print(repaired_code)

        validate_backend_file("app/models/task.py", repaired_code)
        print("\nPASS: Repaired model accepted!")

    assert repaired_code is not None
    assert "from app.database import Base" in repaired_code
    assert "declarative_base" not in repaired_code
    validate_backend_file("app/models/task.py", repaired_code)

if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as mp:
        asyncio.run(test_repair(mp))
bad_repaired_model = """
from sqlalchemy.ext.declarative import declarative_base
from app.database import Base

Base = Base

class Task(Base):
    pass
"""

try:
    validate_backend_file(
        "app/models/task.py",
        bad_repaired_model
    )
    print("ERROR: Bad repaired model was accepted!")
except ValueError:
    print("PASS: Redundant Base declaration rejected.")