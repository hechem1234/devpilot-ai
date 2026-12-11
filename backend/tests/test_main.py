
from fastapi.testclient import TestClient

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
