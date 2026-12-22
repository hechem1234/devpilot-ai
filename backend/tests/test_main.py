
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from app.database.init_db import create_tables
from app.database.session import engine
from app.main import app


# Create a test client
client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to DevPilot AI!",
        "status": "running",
        "version": "0.1.0"
    }


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "application": "DevPilot AI"
    }


def test_lifespan_creates_tables_and_preserves_data():
    assert not app.dependency_overrides

    with TestClient(app) as test_client:
        assert "projects" in inspect(engine).get_table_names()

        response = test_client.post(
            "/projects/",
            json={
                "name": "Startup Lifespan Project",
                "description": "Created on startup temporary DB",
                "frontend_framework": "react",
                "backend_framework": "fastapi",
            },
        )

        assert response.status_code == 201
        created = response.json()
        project_id = created["id"]
        assert created["name"] == "Startup Lifespan Project"
        assert created["status"] == "created"

        create_tables()

        get_response = test_client.get(f"/projects/{project_id}")
        assert get_response.status_code == 200
        assert get_response.json()["id"] == project_id
        assert get_response.json()["name"] == "Startup Lifespan Project"
