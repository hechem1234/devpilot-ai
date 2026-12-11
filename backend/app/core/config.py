
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # Application settings
    APP_NAME: str = "DevPilot AI"
    APP_VERSION: str = "0.1.0"
    APP_DESCRIPTION: str = "Autonomous Full-Stack Developer Agent"
    DATABASE_URL: str = "sqlite:///./devpilot.db"
    # Development settings
    DEBUG: bool = True

    # LLM settings
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:3b"
    CHECKPOINT_DB_PATH: str = "devpilot_checkpoints.sqlite"
    # Environment configuration
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
