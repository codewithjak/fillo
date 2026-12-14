from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")
    MONGO_URI: str
    PORT: int
    db: str
    api_key: SecretStr
    allowed_source_roots: list[Path] = Field(default_factory=list)
    ocr_engine: Literal["tesseract", "claude"] = "tesseract"
    ocr_lang: str = "eng"                       # tesseract languages, e.g. "eng+urd"
    ocr_model: str = "claude-sonnet-5-5"
    anthropic_api_key: str | None = None
    agent_model: str = "claude-sonnet-5"
    remote_source_root: Path = Path("data/remote-sources")
    upload_root: Path = Path("data/uploads")

    # --- agent model switching ---
    agent_provider: Literal["anthropic", "ollama"] = "anthropic"
    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 8192
    agent_temperature: float = 0

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError("API_KEY must contain at least 32 characters")
        return value

settings = Settings()
