"""
Configuration settings for the unified agent system
"""

from pydantic_settings import BaseSettings
from pydantic import ConfigDict


class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", case_sensitive=True, extra="ignore")

    PROJECT_NAME: str = "Unified Agent"
    VERSION: str = "0.1.0"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    API_PREFIX: str = "/api"
    DEFAULT_MODEL: str = "claude-sonnet-4-6"
    DEFAULT_PROVIDER: str = "anthropic"
    ANTHROPIC_API_KEY: str = ""
    AGENT_WORKING_DIR: str = "."
    MAX_CONTEXT_LENGTH: int = 100000
    COMPRESSION_THRESHOLD: float = 0.5
    MAX_TOOL_EXECUTION_TIME: int = 300
    SECRET_KEY: str = "your-secret-key-here"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    BASE_DIR: str = "."
    DATA_DIR: str = "data"
    SKILLS_DIR: str = "skills"
    PLUGINS_DIR: str = "plugins"


# Create settings instance
settings = Settings()