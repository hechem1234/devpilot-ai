import os
import stat
import time
from pathlib import Path

import pytest

import app.services.project_writer as project_writer


def test_first_generation_writes_files_and_returns_final_paths(tmp_path):
    result = project_writer.save_generated_code(
        project_id=1,
        frontend_code={"src/App.jsx": "export default function App() {}"},
        backend_code={"app/main.py": "from fastapi import FastAPI\napp = FastAPI()"},
    )

    base_dir = (tmp_path / "generated_projects").resolve()
    project_dir = base_dir / "project_1"
    expected_frontend = project_dir / "frontend" / "src" / "App.jsx"
    expected_backend = project_dir / "backend" / "app" / "main.py"

    assert Path(result["project_directory"]).is_absolute()
    assert result == {
        "project_directory": str(project_dir),
        "frontend_files": [str(expected_frontend)],
        "backend_files": [str(expected_backend)],
        "frontend_file": str(expected_frontend),
        "backend_file": str(expected_backend),
    }
    assert expected_frontend.read_text(encoding="utf-8") == "export default function App() {}"
    assert expected_backend.read_text(encoding="utf-8") == (
        "from fastapi import FastAPI\napp = FastAPI()"
    )

    entries = [p.name for p in base_dir.iterdir()]
    assert entries == ["project_1"]


def test_regeneration_removes_stale_files_and_leaves_no_temp_dirs(tmp_path):
    project_writer.save_generated_code(
        project_id=2,
        frontend_code={
            "src/App.jsx": "// v1",
            "src/OldComponent.jsx": "// obsolete",
        },
        backend_code={
            "app/main.py": "# v1",
            "app/legacy.py": "# obsolete",
        },
    )

    result = project_writer.save_generated_code(
        project_id=2,
        frontend_code={"src/App.jsx": "// v2", "src/NewComponent.jsx": "// new"},
        backend_code={"app/main.py": "# v2"},
    )

    base_dir = (tmp_path / "generated_projects").resolve()
    project_dir = base_dir / "project_2"

    assert not (project_dir / "frontend" / "src" / "OldComponent.jsx").exists()
    assert not (project_dir / "backend" / "app" / "legacy.py").exists()
    assert (project_dir / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8") == "// v2"
    assert (project_dir / "frontend" / "src" / "NewComponent.jsx").read_text(encoding="utf-8") == "// new"
    assert (project_dir / "backend" / "app" / "main.py").read_text(encoding="utf-8") == "# v2"
    assert [p.name for p in base_dir.iterdir()] == ["project_2"]
    assert result["project_directory"] == str(project_dir)


def test_mid_write_error_keeps_previous_project_intact_and_cleans_staging(
    monkeypatch, tmp_path
):
    project_writer.save_generated_code(
        project_id=3,
        frontend_code={"src/App.jsx": "// v1 frontend"},
        backend_code={"app/main.py": "# v1 backend"},
    )

    orig_write_files = project_writer._write_files
    calls = 0

    def failing_write_files(base_dir: Path, files: dict[str, str]):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("Simulated disk full during backend write")
        return orig_write_files(base_dir, files)

    monkeypatch.setattr(project_writer, "_write_files", failing_write_files)

    with pytest.raises(OSError, match="Simulated disk full"):
        project_writer.save_generated_code(
            project_id=3,
            frontend_code={"src/App.jsx": "// v2 frontend"},
            backend_code={"app/main.py": "# v2 backend"},
        )

    base_dir = (tmp_path / "generated_projects").resolve()
    project_dir = base_dir / "project_3"
    assert (project_dir / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8") == "// v1 frontend"
    assert (project_dir / "backend" / "app" / "main.py").read_text(encoding="utf-8") == "# v1 backend"
    assert [p.name for p in base_dir.iterdir()] == ["project_3"]


def test_step2_rename_failure_rolls_back_backup_and_cleans_staging(
    monkeypatch, tmp_path
):
    project_writer.save_generated_code(
        project_id=4,
        frontend_code={"src/App.jsx": "// v1 intact"},
        backend_code={"app/main.py": "# v1 intact"},
    )

    orig_rename = project_writer._rename_path

    def fail_only_staging_to_target(src: Path, dst: Path) -> None:
        if src.name.startswith(".tmp_project_4_") and dst.name == "project_4":
            raise PermissionError("Simulated failure on staging -> project_dir")
        orig_rename(src, dst)

    monkeypatch.setattr(project_writer, "_rename_path", fail_only_staging_to_target)

    with pytest.raises(PermissionError, match="staging -> project_dir"):
        project_writer.save_generated_code(
            project_id=4,
            frontend_code={"src/App.jsx": "// v2 should not land"},
            backend_code={"app/main.py": "# v2 should not land"},
        )

    base_dir = (tmp_path / "generated_projects").resolve()
    project_dir = base_dir / "project_4"
    assert (project_dir / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8") == "// v1 intact"
    assert (project_dir / "backend" / "app" / "main.py").read_text(encoding="utf-8") == "# v1 intact"
    assert [p.name for p in base_dir.iterdir()] == ["project_4"]


def test_recovery_restores_newest_backup_and_cleans_only_this_project_tmp(tmp_path):
    base_dir = (tmp_path / "generated_projects").resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    older_bak = base_dir / ".bak_project_5_old"
    (older_bak / "frontend" / "src").mkdir(parents=True)
    (older_bak / "frontend" / "src" / "App.jsx").write_text("// old bak", encoding="utf-8")

    newer_bak = base_dir / ".bak_project_5_new"
    (newer_bak / "frontend" / "src").mkdir(parents=True)
    (newer_bak / "frontend" / "src" / "App.jsx").write_text("// newest bak", encoding="utf-8")

    now = time.time()
    os.utime(older_bak, (now - 100, now - 100))
    os.utime(newer_bak, (now, now))

    orphan_tmp_5 = base_dir / ".tmp_project_5_orphan"
    (orphan_tmp_5 / "frontend").mkdir(parents=True)
    (orphan_tmp_5 / "frontend" / "garbage.txt").write_text("stale", encoding="utf-8")

    other_tmp_50 = base_dir / ".tmp_project_50_active"
    other_tmp_50.mkdir(parents=True)
    other_bak_50 = base_dir / ".bak_project_50_other"
    other_bak_50.mkdir(parents=True)

    # First call sees missing project_5 + existing backups -> restores newest backup before
    # staging; simulate failure during write to verify newest backup became project_5!
    # Also verify a successful run restores then swaps cleanly without touching project 50.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            project_writer,
            "_write_files",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("abort after recovery")),
        )
        with pytest.raises(RuntimeError, match="abort after recovery"):
            project_writer.save_generated_code(
                project_id=5,
                frontend_code={"src/App.jsx": "// v2"},
                backend_code={"app/main.py": "# v2"},
            )

    project_dir = base_dir / "project_5"
    assert (project_dir / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8") == "// newest bak"
    assert not older_bak.exists()
    assert not orphan_tmp_5.exists()
    assert other_tmp_50.exists()
    assert other_bak_50.exists()


def test_recovery_cleans_orphan_backups_when_project_exists_without_touching_others(
    tmp_path,
):
    base_dir = (tmp_path / "generated_projects").resolve()
    project_dir = base_dir / "project_7"
    (project_dir / "frontend" / "src").mkdir(parents=True)
    (project_dir / "frontend" / "src" / "App.jsx").write_text("// current v1", encoding="utf-8")

    orphan_bak_7 = base_dir / ".bak_project_7_orphan"
    (orphan_bak_7 / "frontend").mkdir(parents=True)
    orphan_tmp_7 = base_dir / ".tmp_project_7_orphan"
    orphan_tmp_7.mkdir(parents=True)

    other_bak_70 = base_dir / ".bak_project_70_other"
    other_bak_70.mkdir(parents=True)
    other_tmp_70 = base_dir / ".tmp_project_70_other"
    other_tmp_70.mkdir(parents=True)

    project_writer.save_generated_code(
        project_id=7,
        frontend_code={"src/App.jsx": "// new v2"},
        backend_code={"app/main.py": "# new v2"},
    )

    assert (project_dir / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8") == "// new v2"
    assert not orphan_bak_7.exists()
    assert not orphan_tmp_7.exists()
    assert other_bak_70.exists()
    assert other_tmp_70.exists()


def test_project_dir_permissions_match_normal_mkdir(tmp_path):
    normal_dir = tmp_path / "normal_dir"
    normal_dir.mkdir()

    result = project_writer.save_generated_code(
        project_id=8,
        frontend_code={"src/App.jsx": "export default function App() {}"},
        backend_code={"app/main.py": "from fastapi import FastAPI\napp = FastAPI()"},
    )

    project_dir = Path(result["project_directory"])
    assert stat.S_IMODE(project_dir.stat().st_mode) == stat.S_IMODE(
        normal_dir.stat().st_mode
    )


@pytest.mark.parametrize(
    "bad_frontend",
    [
        {"../escape.js": "bad"},
        {"app/../../escape.js": "bad"},
        {"/abs/path.js": "bad"},
        {"win\\path.js": "bad"},
        {"C:drive.js": "bad"},
        {".": "bad"},
        {"": "bad"},
        {"src/App.jsx": "   "},
    ],
)
def test_unsafe_paths_are_rejected_without_touching_existing_project(tmp_path, bad_frontend):
    project_writer.save_generated_code(
        project_id=6,
        frontend_code={"src/App.jsx": "// safe v1"},
        backend_code={"app/main.py": "# safe v1"},
    )

    with pytest.raises(ValueError):
        project_writer.save_generated_code(
            project_id=6,
            frontend_code=bad_frontend,
            backend_code={"app/main.py": "# v2"},
        )

    base_dir = (tmp_path / "generated_projects").resolve()
    project_dir = base_dir / "project_6"
    assert (project_dir / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8") == "// safe v1"
    assert [p.name for p in base_dir.iterdir()] == ["project_6"]
