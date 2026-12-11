from pydantic import BaseModel, Field, ConfigDict
from typing import Optional

class TaskCreate(BaseModel):
    title: str
    description: Optional[str] = None

    class Config:
        from_attributes = True

class TaskUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    completed_date: Optional[str] = None

    class Config:
        from_attributes = True

class TaskResponse(TaskCreate):
    id: int
    created_date: str
    completed_date: Optional[str] = None

    class Config:
        from_attributes = True
        alias_map = {
            "id": "task_id",
            "created_date": "created_date_str",
        }
        json_schema_extra = {
            "example": {
                "task_id": 1,
                "created_date_str": "2023-10-05T12:00:00",
                "title": "Finish task management API",
                "description": "Create task create, update, read, delete API"
            }
        }