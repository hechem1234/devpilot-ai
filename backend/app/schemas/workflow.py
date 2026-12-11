
from typing import Any

from pydantic import BaseModel, Field


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=10)


class ApprovalRequest(BaseModel):
    approved: bool
    feedback: str = ""
    architecture: dict[str, Any] | None = None
