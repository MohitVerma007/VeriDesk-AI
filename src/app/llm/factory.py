"""Construct local model adapters from validated settings."""

from app.config import Settings, settings
from app.llm.ollama import OllamaLLM


def create_llm(config: Settings = settings) -> OllamaLLM:
    from langchain_ollama import ChatOllama

    model = ChatOllama(
        model=config.llm_model,
        base_url=config.ollama_base_url,
        temperature=config.llm_temperature,
        sync_client_kwargs={"timeout": config.llm_timeout_seconds},
        async_client_kwargs={"timeout": config.llm_timeout_seconds},
    )
    return OllamaLLM(model)


def create_embedding_model(config: Settings = settings):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
