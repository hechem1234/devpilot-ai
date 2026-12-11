
import asyncio

from app.llm.ollama_client import ollama_client


async def main():
    prompt = "Explain what an AI agent is in three simple sentences."

    print("Sending prompt to Ollama...")

    try:
        response = await ollama_client.generate(prompt)

        print("\n===== QWEN RESPONSE =====")
        print(response)

    except Exception as error:
        print("\n===== ERROR =====")
        print(error)


if __name__ == "__main__":
    asyncio.run(main())
