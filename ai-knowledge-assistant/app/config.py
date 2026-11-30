from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/knowledge_db"

    embedding_provider: Literal["local_hash", "ollama", "openai", "gemini"] = "local_hash"
    embedding_dim: int = 128
    embedding_model: str = "nomic-embed-text"

    llm_provider: Literal["extractive", "ollama", "openai", "gemini"] = "extractive"
    llm_model: str = "llama3.2"

    ollama_base_url: str = "http://127.0.0.1:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    chunk_size_chars: int = 700
    chunk_overlap_chars: int = 120
    default_top_k: int = 4

    api_base_url: str = "http://127.0.0.1:8000"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
