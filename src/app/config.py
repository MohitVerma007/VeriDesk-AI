"""Validated application settings loaded from environment variables."""

import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class Settings(BaseModel):
    llm_model: str = Field(default="llama3.2:3b", min_length=1)
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", min_length=1
    )
    ollama_base_url: str = Field(default="http://localhost:11434", min_length=1)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    relevance_threshold: float = Field(default=0.35, ge=-1.0, le=1.0)
    chunk_word_limit: int = Field(default=140, ge=40, le=220)
    chunk_overlap_words: int = Field(default=20, ge=0, le=80)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    embedding_timeout_seconds: float = Field(default=60.0, gt=0.0)
    tool_timeout_seconds: float = Field(default=10.0, gt=0.0)
    request_budget_seconds: float = Field(default=150.0, gt=0.0)
    max_retries: int = Field(default=2, ge=1, le=5)
    retry_base_delay_seconds: float = Field(default=0.1, ge=0.0, le=5.0)
    retry_max_delay_seconds: float = Field(default=2.0, ge=0.0, le=30.0)
    max_message_length: int = Field(default=2000, ge=1, le=10000)
    max_history_messages: int = Field(default=20, ge=0, le=100)

    @classmethod
    def from_environment(cls) -> "Settings":
        load_dotenv()
        return cls(
            llm_model=os.getenv("LLM_MODEL", "llama3.2:3b"),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            ollama_base_url=os.getenv(
                "OLLAMA_BASE_URL", "http://localhost:11434"
            ),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
            retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
            relevance_threshold=float(os.getenv("RELEVANCE_THRESHOLD", "0.35")),
            chunk_word_limit=int(os.getenv("CHUNK_WORD_LIMIT", "140")),
            chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "20")),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "60")),
            embedding_timeout_seconds=float(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "60")),
            tool_timeout_seconds=float(os.getenv("TOOL_TIMEOUT_SECONDS", "10")),
            request_budget_seconds=float(os.getenv("REQUEST_BUDGET_SECONDS", "150")),
            max_retries=int(os.getenv("MAX_RETRIES", "2")),
            retry_base_delay_seconds=float(os.getenv("RETRY_BASE_DELAY_SECONDS", "0.1")),
            retry_max_delay_seconds=float(os.getenv("RETRY_MAX_DELAY_SECONDS", "2")),
            max_message_length=int(os.getenv("MAX_MESSAGE_LENGTH", "2000")),
            max_history_messages=int(os.getenv("MAX_HISTORY_MESSAGES", "20")),
        )


settings = Settings.from_environment()
