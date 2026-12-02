"""Validated application settings loaded from environment variables."""

import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator


class Settings(BaseModel):
    llm_model: str = Field(default="@cf/google/gemma-4-26b-a4b-it", min_length=1)
    embedding_model: str = Field(default="gemini-embedding-001", min_length=1)
    embedding_dimension: int = Field(default=3072, ge=1, le=3072)
    gemini_api_key: SecretStr | None = None
    cloudflare_account_id: SecretStr | None = None
    cloudflare_api_token: SecretStr | None = None
    allowed_origins: list[str] = Field(default_factory=list)
    chat_rate_limit_requests: int = Field(default=30, ge=1, le=10000)
    chat_rate_limit_window_seconds: int = Field(default=60, ge=1, le=86400)
    trust_cloudflare_client_ip: bool = False
    # OLD OLLAMA CONFIGURATION
    # Kept intentionally for rollback/reference.
    # ollama_base_url: str = Field(default="http://localhost:11434", min_length=1)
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

    @field_validator("allowed_origins")
    @classmethod
    def validate_allowed_origins(cls, origins: list[str]) -> list[str]:
        normalized = [origin.strip().rstrip("/") for origin in origins if origin.strip()]
        if "*" in normalized:
            raise ValueError("ALLOWED_ORIGINS must not contain a wildcard")
        return normalized

    @classmethod
    def from_environment(cls) -> "Settings":
        load_dotenv()
        return cls(
            llm_model=os.getenv("LLM_MODEL", "@cf/google/gemma-4-26b-a4b-it"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
            embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "3072")),
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            cloudflare_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID") or None,
            cloudflare_api_token=os.getenv("CLOUDFLARE_API_TOKEN") or None,
            allowed_origins=[
                origin.strip()
                for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
                if origin.strip()
            ],
            chat_rate_limit_requests=int(os.getenv("CHAT_RATE_LIMIT_REQUESTS", "30")),
            chat_rate_limit_window_seconds=int(os.getenv("CHAT_RATE_LIMIT_WINDOW_SECONDS", "60")),
            trust_cloudflare_client_ip=os.getenv(
                "TRUST_CLOUDFLARE_CLIENT_IP", "false"
            ).strip().casefold() in {"1", "true", "yes"},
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

    @staticmethod
    def require_secret(value: SecretStr | None, variable: str) -> str:
        if value is None or not value.get_secret_value().strip():
            raise ValueError(f"{variable} is not set")
        return value.get_secret_value()

    def require_gemini_api_key(self) -> str:
        return self.require_secret(self.gemini_api_key, "GEMINI_API_KEY")

    def require_cloudflare_credentials(self) -> tuple[str, str]:
        account_id = self.require_secret(self.cloudflare_account_id, "CLOUDFLARE_ACCOUNT_ID")
        api_token = self.require_secret(self.cloudflare_api_token, "CLOUDFLARE_API_TOKEN")
        return account_id, api_token


settings = Settings.from_environment()
