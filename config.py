"""Central configuration. Everything tunable lives here and can be overridden
in `.env` without touching code (environment variables win over `.env`)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Credentials / generation provider (Groq is OpenAI-compatible) ---
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    chat_model: str = "openai/gpt-oss-120b"
    fallback_chat_model: str = "llama-3.1-8b-instant"
    answer_language: str = "English"
    temperature: float = 0.2
    max_tokens: int = 1024
    max_history_turns: int = 2
    request_timeout: float = 60.0

    # --- Retrieval ---
    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    top_k: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 120
    min_chunk_chars: int = 40

    # --- Storage ---
    data_dir: Path = PROJECT_ROOT / "data"
    collection_name: str = "documents"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def is_groq_configured(self) -> bool:
        return bool(self.groq_api_key.strip())

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
