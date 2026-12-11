
from app.agents.backend_developer import validate_backend_file


def test_valid_schema_inheritance():
    content = """
from pydantic import BaseModel

class TaskBase(BaseModel):
    title: str

class Task(TaskBase):
    id: int
"""

    validate_backend_file("app/schemas/task.py", content)
    print("PASS: Valid Pydantic schema inheritance accepted.")


def test_invalid_route_in_schema():
    content = """
from fastapi import APIRouter

router = APIRouter()

@router.get("/tasks")
def get_tasks():
    return []
"""

    try:
        validate_backend_file("app/schemas/task.py", content)
        raise AssertionError("Invalid schema was accepted.")

    except ValueError:
        print("PASS: API route rejected in schema file.")


def test_invalid_model_in_database():
    content = """
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class Task(Base):
    pass
"""

    try:
        validate_backend_file("app/database.py", content)
        raise AssertionError("Invalid database file was accepted.")

    except ValueError:
        print("PASS: ORM model rejected in database.py.")


def test_invalid_model_in_main():
    content = """
from app.database import Base

class Task(Base):
    pass
"""

    try:
        validate_backend_file("app/main.py", content)
        raise AssertionError("Invalid main.py was accepted.")

    except ValueError:
        print("PASS: ORM model rejected in main.py.")


def test_valid_model():
    content = """
from sqlalchemy import Column, Integer, String
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True)
    title = Column(String)
"""

    validate_backend_file("app/models/task.py", content)
    print("PASS: Valid SQLAlchemy model accepted.")


if __name__ == "__main__":
    test_valid_schema_inheritance()
    test_invalid_route_in_schema()
    test_invalid_model_in_database()
    test_invalid_model_in_main()
    test_valid_model()

    print("\\nALL ARCHITECTURE VALIDATOR TESTS PASSED!")
