
import asyncio

from app.agents.requirement_analyst import analyze_requirements


async def main():
    prompt = """
    Create an e-commerce website with:
    - User authentication
    - Product management
    - Shopping cart
    - Online payment
    """

    result = await analyze_requirements(prompt)

    print("\n===== REQUIREMENT ANALYSIS =====\n")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
