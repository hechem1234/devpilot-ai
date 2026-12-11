
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.llm.ollama_client import ollama_client


router = APIRouter(
    prefix="/chat",
    tags=["AI Chat"]
)


class ChatRequest(BaseModel):
    prompt: str


class ChatResponse(BaseModel):
    response: str


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):

    try:
        ai_response = await ollama_client.generate(
            request.prompt
        )

        return ChatResponse(response=ai_response)

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"AI service error: {str(error)}"
        )
