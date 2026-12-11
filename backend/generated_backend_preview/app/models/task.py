from sqlalchemy import Column, Integer, String, DateTime
from app.database import Base

class Task(Base):
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, index=True)
    description = Column(String)
    created_date = Column(DateTime, default=DateTime.utcnow)
    completed_date = Column(DateTime)