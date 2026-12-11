
import asyncio
import time
from pathlib import Path
from app.agents.backend_developer import generate_backend_project

async def main():
    architecture = {
        "project_name": "TaskManagementApp",
        "overview": "Simple task management application.",
        "backend": {
            "framework": "fastapi",
            "modules": [
                {
                    "ModuleName": "tasks",
                    "responsibility": "Task CRUD operations."
                },
                {
                    "ModuleName": "models",
                    "responsibility": "SQLAlchemy Task model."
                },
                {
                    "ModuleName": "schemas",
                    "responsibility": "Request validation."
                },
                {
                    "ModuleName": "database",
                    "responsibility": "SQLite configuration."
                }
            ]
        }
    }

    start = time.time()

    try:
        files = await generate_backend_project(
            requirements=(
                "Build a task management API. "
                "Support creating, viewing, updating, "
                "completing and deleting tasks. "
                "Use FastAPI and SQLite. No authentication."
            ),
            architecture=architecture,
            backend_framework="fastapi"
        )

        print("\nGENERATION SUCCESSFUL")
        print("Number of files:", len(files))
        output_dir = Path("generated_backend_preview")

        for file_path, content in files.items():
            target = output_dir / file_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        print(f"\nGenerated files saved in: {output_dir.resolve()}")
        for path in files:
            print("-", path)

        print("Time:", round(time.time() - start, 2), "seconds")

    except Exception as error:
        print("\nGENERATION FAILED")
        print(type(error).__name__, str(error))


if __name__ == "__main__":
    asyncio.run(main())
