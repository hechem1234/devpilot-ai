
from app.agents.backend_developer import validate_backend_project


def test_valid_project():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()
""",
        "app/models/task.py": """
from sqlalchemy import Column, Integer
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True)
""",
        "app/schemas/task.py": """
from pydantic import BaseModel

class TaskResponse(BaseModel):
    id: int
""",
        "app/main.py": """
from app.models.task import Task
from app.schemas.task import TaskResponse
"""
    }

    validate_backend_project(files)

    print("PASS: Valid project accepted.")


def test_invalid_import():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()
""",
        "app/models/task.py": """
from sqlalchemy import Column, Integer
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True)
""",
        "app/main.py": """
from app.models.task import UnknownModel
"""
    }

    try:
        validate_backend_project(files)
        raise AssertionError("Invalid import was accepted.")

    except ValueError as exc:
        print("PASS: Invalid internal import rejected.")
        print("Reason:", exc)
def test_duplicate_models():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()
""",
        "app/models/task.py": """
from sqlalchemy import Column, Integer
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True)
""",
        "app/models/project.py": """
from sqlalchemy import Column, Integer
from app.database import Base

class Task(Base):
    __tablename__ = "projects"
    id = Column(Integer, primary_key=True)
"""
    }

    try:
        validate_backend_project(files)
        raise AssertionError("Duplicate model was accepted.")

    except ValueError as exc:
        print("PASS: Duplicate ORM model rejected.")
        print("Reason:", exc)

def test_model_duplicated_in_database():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class Task:
    pass
""",
        "app/models/task.py": """
from sqlalchemy import Column, Integer
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True)
"""
    }

    try:
        validate_backend_project(files)
        raise AssertionError(
            "Database model duplication was accepted."
        )

    except ValueError as exc:

        if "defined in both" not in str(exc):
            raise

        print("PASS: Model duplication in database.py rejected.")
        print("Reason:", exc)
def test_invalid_file_architecture():

    files = {
        "app/database.py": """
from fastapi import FastAPI

app = FastAPI()
"""
    }

    try:
        validate_backend_project(files)
        raise AssertionError(
            "Invalid database architecture was accepted."
        )

    except ValueError as exc:
        print("PASS: Invalid database architecture rejected.")
        print("Reason:", exc)
def test_valid_relative_import():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()
""",
        "app/models/task.py": """
from sqlalchemy import Column, Integer
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True)
""",
        "app/routers/task.py": """
from ..models.task import Task
"""
    }

    validate_backend_project(files)

    print("PASS: Valid relative import accepted.")
def test_invalid_relative_import():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()
""",
        "app/models/task.py": """
from sqlalchemy import Column, Integer
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True)
""",
        "app/routers/task.py": """
from ..models.task import UnknownModel
"""
    }

    try:
        validate_backend_project(files)
        raise AssertionError(
            "Invalid relative import was accepted."
        )

    except ValueError as exc:

        if "UnknownModel" not in str(exc):
            raise

        print("PASS: Invalid relative import rejected.")
        print("Reason:", exc)
def test_missing_internal_module():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()
""",
        "app/main.py": """
from app.services.task_service import TaskService
"""
    }

    try:
        validate_backend_project(files)

        raise AssertionError(
            "Missing internal module was accepted."
        )

    except ValueError as exc:

        assert "app.services.task_service" in str(exc)

        print("PASS: Missing internal module rejected.")
        print("Reason:", exc)
def test_missing_internal_module_with_plain_import():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()
""",
        "app/main.py": """
import app.services.task_service
"""
    }

    try:
        validate_backend_project(files)

        raise AssertionError(
            "Missing internal module was accepted."
        )

    except ValueError as exc:

        assert "app.services.task_service" in str(exc)

        print("PASS: Missing module with plain import rejected.")
        print("Reason:", exc)
def test_missing_relative_module():

    files = {
        "app/database.py": """
from sqlalchemy.orm import declarative_base

Base = declarative_base()
""",
        "app/routers/task.py": """
from ..services.task_service import TaskService
"""
    }

    try:
        validate_backend_project(files)

        raise AssertionError(
            "Missing relative module was accepted."
        )

    except ValueError as exc:

        assert "app.services.task_service" in str(exc)

        print("PASS: Missing relative module rejected.")
        print("Reason:", exc)
if __name__ == "__main__":

    test_valid_project()
    test_invalid_import()
    test_duplicate_models()
    test_model_duplicated_in_database()
    test_invalid_file_architecture()
    test_valid_relative_import()
    test_invalid_relative_import()
    test_missing_internal_module()
    print("\nALL GLOBAL VALIDATOR TESTS PASSED!")
