
import asyncio
import json

from app.graph.workflow import devpilot_graph


async def main():

    result = await devpilot_graph.ainvoke({
        "project_id": 1,
        "user_prompt": """
        Create an e-commerce website.

        Features:
        - User authentication
        - Product management
        - Shopping cart
        - Online payment
        """,
        "frontend_framework": "react",
        "backend_framework": "fastapi"
    })

    print("\n===== REQUIREMENTS =====\n")
    print(result["requirements"])

    print("\n===== TECHNICAL ARCHITECTURE =====\n")
    print(
        json.dumps(
            result["architecture"],
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
