
import asyncio

from app.agents.backend_developer import generate_backend_project


async def main():

    requirements = """
    Create a simple task management application.

    Features:
    - Create a task.
    - List all tasks.
    - Get a task by ID.
    - Update a task.
    - Delete a task.

    Each task has:
    - id
    - title
    - description
    - status
    - creation_date

    Technologies:
    - FastAPI
    - SQLite
    - SQLAlchemy

    Do not implement authentication, users or roles.
    """

    architecture = {
        "backend": "FastAPI",
        "database": "SQLite",
        "orm": "SQLAlchemy",
        "architecture": "Layered architecture",
    }

    files = await generate_backend_project(
        requirements=requirements,
        architecture=architecture,
        backend_framework="fastapi",
    )

    print("\n========== GENERATED PROJECT ==========")

    for file_path, content in files.items():
        print(f"\nFILE: {file_path}")
        print("-" * 50)
        print(content)

    print("\nTotal generated files:", len(files))


if __name__ == "__main__":
    asyncio.run(main())
