"""Query embedding and ranked vector retrieval."""

from app.config import Settings, settings
from app.rag.embeddings import Embedder
from app.rag.models import RetrievedChunk
from app.rag.store import VectorStore
from app.reliability.execution import RequestBudget, run_with_retries


class Retriever:
    def __init__(
        self, store: VectorStore, embedder: Embedder, default_k: int | None = None,
        config: Settings = settings,
    ):
        self.store = store
        self.embedder = embedder
        self.config = config
        self.default_k = default_k if default_k is not None else config.retrieval_top_k

    def search(
        self, query: str, k: int | None = None, budget: RequestBudget | None = None
    ) -> list[RetrievedChunk]:
        request_budget = budget or RequestBudget(self.config.request_budget_seconds)
        vector = run_with_retries(
            lambda _timeout: self.embedder.embed_query(query),
            operation_name="Query embedding",
            timeout_seconds=self.config.embedding_timeout_seconds,
            budget=request_budget,
            config=self.config,
        )
        return self.store.search(vector, k or self.default_k)
