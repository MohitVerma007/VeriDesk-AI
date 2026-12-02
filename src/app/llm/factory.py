"""Construct Cloudflare and Gemini adapters from validated settings."""

from app.config import Settings, settings
from app.llm.cloudflare import CloudflareLLM, cloudflare_chat_model_class


def create_llm(config: Settings = settings) -> CloudflareLLM:
    account_id, api_token = config.require_cloudflare_credentials()
    from langchain_openai import ChatOpenAI

    model_type = cloudflare_chat_model_class(ChatOpenAI)
    model = model_type(
        model=config.llm_model,
        base_url=(
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{account_id}/ai/v1"
        ),
        api_key=api_token,
        temperature=config.llm_temperature,
        timeout=config.llm_timeout_seconds,
        max_retries=0,
    )
    return CloudflareLLM(model)


def create_embedding_model(config: Settings = settings, *, task_type: str):
    api_key = config.require_gemini_api_key()
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=config.embedding_model,
        google_api_key=api_key,
        task_type=task_type,
        output_dimensionality=config.embedding_dimension,
    )


# OLD OLLAMA IMPLEMENTATION
# Kept intentionally for rollback/reference.
# from langchain_ollama import ChatOllama
#
# def create_ollama_llm(config: Settings = settings):
#     model = ChatOllama(
#         model=config.llm_model,
#         base_url=config.ollama_base_url,
#         temperature=config.llm_temperature,
#         sync_client_kwargs={"timeout": config.llm_timeout_seconds},
#         async_client_kwargs={"timeout": config.llm_timeout_seconds},
#     )
#     return OllamaLLM(model)

# OLD HUGGINGFACE EMBEDDING IMPLEMENTATION
# Kept intentionally for rollback/reference.
# def create_huggingface_embedding_model(config: Settings = settings):
#     from langchain_huggingface import HuggingFaceEmbeddings
#     return HuggingFaceEmbeddings(
#         model_name=config.embedding_model,
#         encode_kwargs={"normalize_embeddings": True},
#     )
