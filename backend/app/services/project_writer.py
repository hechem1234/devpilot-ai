import os
import shutil
import threading
import uuid
from pathlib import Path, PurePosixPath


GENERATED_PROJECTS_DIR = (
    Path(__file__).resolve().parents[2] / "generated_projects"
)

_PROJECT_LOCKS_GUARD = threading.Lock()
_PROJECT_LOCKS: dict[int, threading.Lock] = {}


def _get_project_lock(project_id: int) -> threading.Lock:
    with _PROJECT_LOCKS_GUARD:
        lock = _PROJECT_LOCKS.get(project_id)
        if lock is None:
            lock = threading.Lock()
            _PROJECT_LOCKS[project_id] = lock
        return lock


def _create_staging_dir(base_dir: Path, project_id: int) -> Path:
    """Create a sibling staging directory using standard umask permissions."""

    while True:
        candidate = base_dir / f".tmp_project_{project_id}_{uuid.uuid4().hex}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue


def _rename_path(src: Path, dst: Path) -> None:
    os.replace(src, dst)


def _validate_files(files: dict[str, str], section: str) -> None:
    """Validate generated file paths and contents."""

    if not isinstance(files, dict) or not files:
        raise ValueError(f"{section} files must be a non-empty dictionary.")

    for file_path, content in files.items():

        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("File paths must be non-empty strings.")

        if "\\" in file_path or ":" in file_path:
            raise ValueError(f"Invalid file path: {file_path}")

        path = PurePosixPath(file_path)

        if (
            path.is_absolute()
            or ".." in path.parts
            or not path.parts
            or "." in path.parts
        ):
            raise ValueError(f"Unsafe file path: {file_path}")

        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Invalid or empty file: {file_path}")


def _write_files(base_dir: Path, files: dict[str, str]) -> list[str]:
    """Create directories and write all generated files."""

    written_files = []

    for file_path, content in files.items():

        destination = base_dir.joinpath(*PurePosixPath(file_path).parts)

        destination.parent.mkdir(parents=True, exist_ok=True)

        destination.write_text(
            content,
            encoding="utf-8"
        )

        written_files.append(str(destination))

    return written_files


def _verify_written_files(base_dir: Path, files: dict[str, str]) -> None:
    """Verify all staged files exist and match their expected content."""

    for file_path, expected_content in files.items():
        target = base_dir.joinpath(*PurePosixPath(file_path).parts)
        if not target.is_file():
            raise IOError(f"Staged file is missing: {target}")
        if target.read_text(encoding="utf-8") != expected_content:
            raise IOError(f"Staged file content mismatch: {target}")


def _recover_project_state(
    base_dir: Path,
    project_dir: Path,
    project_id: int,
) -> None:
    """
    Recover from an interrupted swap for this project only:
    - If project_<id> is missing and a .bak_project_<id>_* exists, restore the newest backup.
    - Remove orphan .tmp_project_<id>_* directories belonging to this project.
    """

    bak_prefix = f".bak_project_{project_id}_"
    tmp_prefix = f".tmp_project_{project_id}_"

    if not project_dir.exists():
        backups = [
            entry
            for entry in base_dir.iterdir()
            if entry.is_dir() and entry.name.startswith(bak_prefix)
        ]
        if backups:
            backups.sort(
                key=lambda entry: (entry.stat().st_mtime_ns, entry.name),
                reverse=True,
            )
            _rename_path(backups[0], project_dir)

    if project_dir.exists():
        for entry in base_dir.iterdir():
            if entry.is_dir() and entry.name.startswith(bak_prefix):
                shutil.rmtree(entry, ignore_errors=True)

    for entry in base_dir.iterdir():
        if entry.is_dir() and entry.name.startswith(tmp_prefix):
            shutil.rmtree(entry, ignore_errors=True)


def _final_file_paths(base_dir: Path, files: dict[str, str]) -> list[str]:
    return [
        str(base_dir.joinpath(*PurePosixPath(file_path).parts))
        for file_path in files
    ]


def save_generated_code(
    project_id: int,
    frontend_code: dict[str, str] | str,
    backend_code: dict[str, str] | str
) -> dict:
    """
    Save a complete multi-file frontend and backend project safely using staging.

    Strings are temporarily supported for backward compatibility.
    """

    # Temporary compatibility with the previous single-file workflow.
    if isinstance(frontend_code, str):
        frontend_code = {"src/App.jsx": frontend_code}

    if isinstance(backend_code, str):
        backend_code = {"main.py": backend_code}

    _validate_files(frontend_code, "Frontend")
    _validate_files(backend_code, "Backend")

    base_dir = Path(GENERATED_PROJECTS_DIR).resolve()
    project_dir = base_dir / f"project_{project_id}"

    with _get_project_lock(project_id):
        base_dir.mkdir(parents=True, exist_ok=True)
        _recover_project_state(base_dir, project_dir, project_id)

        staging_dir = _create_staging_dir(base_dir, project_id)

        try:
            staging_frontend_dir = staging_dir / "frontend"
            staging_backend_dir = staging_dir / "backend"

            _write_files(staging_frontend_dir, frontend_code)
            _write_files(staging_backend_dir, backend_code)

            _verify_written_files(staging_frontend_dir, frontend_code)
            _verify_written_files(staging_backend_dir, backend_code)

            if not project_dir.exists():
                _rename_path(staging_dir, project_dir)
            else:
                backup_dir = (
                    base_dir / f".bak_project_{project_id}_{uuid.uuid4().hex}"
                )
                _rename_path(project_dir, backup_dir)
                try:
                    _rename_path(staging_dir, project_dir)
                except Exception:
                    if not project_dir.exists() and backup_dir.exists():
                        _rename_path(backup_dir, project_dir)
                    raise
                shutil.rmtree(backup_dir, ignore_errors=True)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    final_frontend_dir = project_dir / "frontend"
    final_backend_dir = project_dir / "backend"
    frontend_files = _final_file_paths(final_frontend_dir, frontend_code)
    backend_files = _final_file_paths(final_backend_dir, backend_code)

    return {
        "project_directory": str(project_dir),
        "frontend_files": frontend_files,
        "backend_files": backend_files,
        "frontend_file": frontend_files[0],
        "backend_file": backend_files[0],
    }
