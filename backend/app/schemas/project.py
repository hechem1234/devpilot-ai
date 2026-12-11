
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class ProjectCreate(BaseModel):
    """Schema for creating a project."""

    name: str = Field(
        min_length=2,
        max_length=150
    )

    description: str | None = None

    frontend_framework: Literal["react", "angular", "vue"] = "react"
    backend_framework: Literal["fastapi", "nodejs"] = "fastapi"


class ProjectUpdate(BaseModel):
    """Schema for updating a project."""

    name: str | None = Field(
        default=None,
        min_length=2,
        max_length=150
    )

    description: str | None = None

    frontend_framework: Literal["react", "angular", "vue"] | None = None
    backend_framework: Literal["fastapi", "nodejs"] | None = None

    status: str | None = None


class ProjectResponse(BaseModel):
    """Schema for returning project data."""

    id: int
    name: str
    description: str | None
    frontend_framework: str
    backend_framework: str
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
