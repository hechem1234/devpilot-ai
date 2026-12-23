import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_TEST_TEMP_DIR = Path(tempfile.mkdtemp(prefix="devpilot_test_"))
_TEST_DB_PATH = _TEST_TEMP_DIR / "test_devpilot.db"
_TEST_CHECKPOINT_DB_PATH = _TEST_TEMP_DIR / "test_checkpoints.sqlite"

os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB_PATH.as_posix()}"
os.environ["CHECKPOINT_DB_PATH"] = str(_TEST_CHECKPOINT_DB_PATH)


def pytest_sessionfinish(session, exitstatus):
    session_mod = sys.modules.get("app.database.session")
    if session_mod is not None:
        session_mod.engine.dispose()
    shutil.rmtree(_TEST_TEMP_DIR, ignore_errors=True)


@pytest.fixture(autouse=True)
def block_real_ollama(monkeypatch):
    from app.llm.ollama_client import OllamaClient

    async def _blocked_generate(self, *args, **kwargs):
        raise RuntimeError("Appel Ollama réel interdit dans les tests")

    monkeypatch.setattr(OllamaClient, "generate", _blocked_generate)
    monkeypatch.setattr(OllamaClient, "generate_with_metadata", _blocked_generate)


@pytest.fixture(autouse=True)
def isolate_generated_projects_dir(monkeypatch, tmp_path):
    from app.services import project_writer

    monkeypatch.setattr(
        project_writer,
        "GENERATED_PROJECTS_DIR",
        tmp_path / "generated_projects",
    )
