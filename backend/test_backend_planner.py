
import asyncio

from app.agents.backend_developer import plan_backend_files


async def main():
    requirements = """
    Create a simple task management application.
    Each task has:
    - title
    - description
    - status
    - creation date

    Users can create, view, update, complete and delete tasks.

    Do not implement authentication, user accounts, roles
    or real-time updates.
    """

    architecture = {
        "project_name": "Task Management",
        "backend": {
            "framework": "FastAPI",
            "database": "SQLite",
            "architecture": [
                "API routes",
                "Models",
                "Schemas",
                "Services",
                "Database configuration"
            ]
        }
    }

    files = await plan_backend_files(
        requirements=requirements,
        architecture=architecture,
        backend_framework="fastapi"
    )

    print("\n========== BACKEND FILE PLAN ==========")

    for file_path in files:
        print("-", file_path)

    print("\nTotal files:", len(files))


if __name__ == "__main__":
    asyncio.run(main())
