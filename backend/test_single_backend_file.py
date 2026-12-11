
import asyncio

from app.agents.backend_developer import generate_backend_file


async def main():
    requirements = """
    Create a task management application using FastAPI and SQLite.

    Tasks have:
    - id
    - title
    - description
    - status
    - creation_date

    Do not implement authentication or user accounts.
    """

    architecture = {
        "database": "SQLite",
        "orm": "SQLAlchemy",
        "backend": "FastAPI"
    }

    content = await generate_backend_file(
        file_path="app/models/task.py",
        requirements=requirements,
        architecture=architecture,
        backend_framework="fastapi"
    )

    print("\n========== GENERATED DATABASE FILE ==========\n")
    print(content)
    print("\n========== END ==========")

    with open("generated_model_test.py", "w", encoding="utf-8") as file:
        file.write(content)

if __name__ == "__main__":
    asyncio.run(main())
