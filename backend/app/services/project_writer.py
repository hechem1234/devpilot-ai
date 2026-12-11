
from pathlib import Path, PurePosixPath


GENERATED_PROJECTS_DIR = (
    Path(__file__).resolve().parents[2] / "generated_projects"
)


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


def save_generated_code(
    project_id: int,
    frontend_code: dict[str, str] | str,
    backend_code: dict[str, str] | str
) -> dict:
    """
    Save a complete multi-file frontend and backend project.

    Strings are temporarily supported for backward compatibility.
    """

    # Temporary compatibility with the previous single-file workflow.
    if isinstance(frontend_code, str):
        frontend_code = {"src/App.jsx": frontend_code}

    if isinstance(backend_code, str):
        backend_code = {"main.py": backend_code}

    _validate_files(frontend_code, "Frontend")
    _validate_files(backend_code, "Backend")

    project_dir = GENERATED_PROJECTS_DIR / f"project_{project_id}"

    frontend_dir = project_dir / "frontend"
    backend_dir = project_dir / "backend"

    frontend_files = _write_files(frontend_dir, frontend_code)
    backend_files = _write_files(backend_dir, backend_code)

    return {
        "project_directory": str(project_dir),
        "frontend_files": frontend_files,
        "backend_files": backend_files,
        "frontend_file": frontend_files[0],
        "backend_file": backend_files[0]
    }
