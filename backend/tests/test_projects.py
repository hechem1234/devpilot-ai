
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.database.base import Base
from app.database.session import get_db


# Temporary in-memory database for tests
TEST_DATABASE_URL = "sqlite://"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine
)


@pytest.fixture
def client():
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)


def test_create_project(client):
    response = client.post(
        "/projects/",
        json={
            "name": "E-commerce Platform",
            "description": "Online shopping application",
            "frontend_framework": "react",
            "backend_framework": "fastapi"
        }
    )

    assert response.status_code == 201

    data = response.json()
    assert data["name"] == "E-commerce Platform"
    assert data["status"] == "created"


def test_create_project_invalid_framework(client):
    response = client.post(
        "/projects/",
        json={
            "name": "Invalid Project",
            "frontend_framework": "django",
            "backend_framework": "fastapi"
        }
    )

    assert response.status_code == 422


def test_get_all_projects(client):
    client.post(
        "/projects/",
        json={"name": "Project One"}
    )

    client.post(
        "/projects/",
        json={"name": "Project Two"}
    )

    response = client.get("/projects/")

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_get_project_by_id(client):
    created = client.post(
        "/projects/",
        json={"name": "My Project"}
    )

    project_id = created.json()["id"]

    response = client.get(f"/projects/{project_id}")

    assert response.status_code == 200
    assert response.json()["name"] == "My Project"


def test_get_nonexistent_project(client):
    response = client.get("/projects/9999")

    assert response.status_code == 404


def test_update_project(client):
    created = client.post(
        "/projects/",
        json={"name": "Original Project"}
    )

    project_id = created.json()["id"]

    response = client.patch(
        f"/projects/{project_id}",
        json={"name": "Updated Project"}
    )

    assert response.status_code == 200
    assert response.json()["name"] == "Updated Project"


def test_delete_project(client):
    created = client.post(
        "/projects/",
        json={"name": "Project To Delete"}
    )

    project_id = created.json()["id"]

    response = client.delete(f"/projects/{project_id}")

    assert response.status_code == 200

    check_response = client.get(f"/projects/{project_id}")

    assert check_response.status_code == 404


def test_delete_nonexistent_project(client):
    response = client.delete("/projects/9999")

    assert response.status_code == 404
