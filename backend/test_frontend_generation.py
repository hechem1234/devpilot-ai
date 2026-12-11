
import asyncio
import time

from app.agents.frontend_developer import generate_frontend

async def main():
    architecture = {
        "project_name": "TaskManagementApp",
        "overview": "Simple task management application.",
        "frontend": {
            "framework": "react",
            "components": [
                {
                    "ComponentName": "TaskList",
                    "responsibility": "Display tasks."
                },
                {
                    "ComponentName": "TaskForm",
                    "responsibility": "Create and update tasks."
                }
            ]
        }
    }

    start = time.time()

    try:
        files = await generate_frontend(
            requirements=(
                "Build a task management application. "
                "Users can create, view, update, complete "
                "and delete tasks. No authentication."
            ),
            architecture=architecture,
            frontend_framework="react"
        )

        print("\nGENERATION SUCCESSFUL")
        print("Number of files:", len(files))

        for path in files:
            print("-", path)

        print("Time:", round(time.time() - start, 2), "seconds")

    except Exception as error:
        print("\nGENERATION FAILED")
        print(type(error).__name__, str(error))


if __name__ == "__main__":
    asyncio.run(main())
