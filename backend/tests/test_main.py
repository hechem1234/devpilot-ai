
import copy
import logging
import logging.config

import uvicorn.config
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from app.database.init_db import create_tables
from app.database.session import engine
from app.main import app, configure_logging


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


def test_configure_logging_enables_app_info_without_overriding_uvicorn():
    root_logger = logging.getLogger()
    uvicorn_logger = logging.getLogger("uvicorn")
    uvicorn_error_logger = logging.getLogger("uvicorn.error")

    saved_root_handlers = list(root_logger.handlers)
    saved_root_level = root_logger.level
    saved_uvicorn_handlers = list(uvicorn_logger.handlers)
    saved_uvicorn_level = uvicorn_logger.level
    saved_uvicorn_propagate = uvicorn_logger.propagate
    saved_uvicorn_error_level = uvicorn_error_logger.level

    try:
        logging.config.dictConfig(copy.deepcopy(uvicorn.config.LOGGING_CONFIG))
        root_logger.handlers.clear()
        root_logger.setLevel(logging.WARNING)

        assert not logging.getLogger("app.llm.ollama_client").isEnabledFor(logging.INFO)
        uvicorn_handlers_before = list(uvicorn_logger.handlers)

        configure_logging()

        assert logging.getLogger("app.llm.ollama_client").isEnabledFor(logging.INFO)
        assert uvicorn_logger.handlers == uvicorn_handlers_before
        assert uvicorn_logger.propagate is False
        assert uvicorn_error_logger.isEnabledFor(logging.INFO)
    finally:
        root_logger.handlers[:] = saved_root_handlers
        root_logger.setLevel(saved_root_level)
        uvicorn_logger.handlers[:] = saved_uvicorn_handlers
        uvicorn_logger.setLevel(saved_uvicorn_level)
        uvicorn_logger.propagate = saved_uvicorn_propagate
        uvicorn_error_logger.setLevel(saved_uvicorn_error_level)
