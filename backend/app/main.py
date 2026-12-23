
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from app.api.projects import router as projects_router
from app.core.config import settings
from app.api.chat import router as chat_router
from app.api.workflow import router as workflow_router
from app.database.init_db import create_tables
from app.graph.runtime import workflow_runtime


def configure_logging() -> None:
    """Configure root INFO logging without overriding existing logger config."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    create_tables()
    await workflow_runtime.start()

    try:
        yield
    finally:
        await workflow_runtime.stop()
app = FastAPI(
    title=settings.APP_NAME,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
    lifespan=lifespan

)
app.include_router(chat_router)
app.include_router(projects_router)
app.include_router(workflow_router)
@app.get("/")
def home():
    return {
        "message": f"Welcome to {settings.APP_NAME}!",
        "status": "running",
        "version": settings.APP_VERSION
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": settings.APP_NAME
    }
