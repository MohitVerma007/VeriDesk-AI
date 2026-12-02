"""Gemini embeddings and deterministic offline test backend."""

import hashlib
import re
from threading import Lock
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from app.config import Settings, settings
from app.llm.factory import create_embedding_model
from app.reliability.execution import RequestBudget, run_with_retries


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalized(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return np.divide(array, norms, out=np.zeros_like(array), where=norms != 0)


class GeminiEmbedder:
    DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
    QUERY_TASK = "RETRIEVAL_QUERY"
    MAX_BATCH_SIZE = 100

    def __init__(self, model: object | None = None, config: Settings = settings):
        self._model = model
        self._config = config
        self._model_lock = Lock()
        self._task_models: dict[str, object] = {}

    @property
    def embedding_model(self) -> str:
        return self._config.embedding_model

    def _get_model(self, task_type: str):
        if self._model is not None:
            return self._model
        if task_type not in self._task_models:
            with self._model_lock:
                if task_type not in self._task_models:
                    self._task_models[task_type] = create_embedding_model(
                        self._config, task_type=task_type
                    )
        return self._task_models[task_type]

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        values = list(texts)
        if not values:
            return np.empty((0, self._config.embedding_dimension), dtype=np.float32)
        budget = RequestBudget(self._config.request_budget_seconds)
        vectors: list[list[float]] = []
        for start in range(0, len(values), self.MAX_BATCH_SIZE):
            batch = values[start : start + self.MAX_BATCH_SIZE]
            result = run_with_retries(
                lambda _timeout, batch=batch: self._get_model(
                    self.DOCUMENT_TASK
                ).embed_documents(batch),
                operation_name="Gemini document embeddings",
                timeout_seconds=self._config.embedding_timeout_seconds,
                budget=budget,
                config=self._config,
            )
            vectors.extend(result)
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self._config.embedding_dimension:
            raise ValueError(
                "Gemini returned an embedding with an unexpected dimension "
                f"(expected {self._config.embedding_dimension})"
            )
        return _normalized(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        budget = RequestBudget(self._config.request_budget_seconds)
        vector = run_with_retries(
            lambda _timeout: self._get_model(self.QUERY_TASK).embed_query(text),
            operation_name="Gemini query embedding",
            timeout_seconds=self._config.embedding_timeout_seconds,
            budget=budget,
            config=self._config,
        )
        result = _normalized(np.asarray(vector))[0]
        if result.size != self._config.embedding_dimension:
            raise ValueError(
                "Gemini returned an embedding with an unexpected dimension "
                f"(expected {self._config.embedding_dimension})"
            )
        return result


# Existing evaluation imports this symbol; route it through Gemini without changing eval scripts.
HFEmbedder = GeminiEmbedder


# OLD HUGGINGFACE EMBEDDING IMPLEMENTATION
# Kept intentionally for rollback/reference.
# class HFEmbedder:
#     def __init__(self, model: object | None = None, config: Settings = settings):
#         self._model = model
#         self._config = config
#         self._model_lock = Lock()
#
#     def _get_model(self):
#         if self._model is None:
#             with self._model_lock:
#                 if self._model is None:
#                     self._model = create_huggingface_embedding_model(self._config)
#         return self._model
#
#     def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
#         budget = RequestBudget(self._config.request_budget_seconds)
#         vectors = run_with_retries(
#             lambda _timeout: self._get_model().embed_documents(list(texts)),
#             operation_name="Embedding documents",
#             timeout_seconds=self._config.embedding_timeout_seconds,
#             budget=budget,
#             config=self._config,
#         )
#         return _normalized(np.asarray(vectors))
#
#     def embed_query(self, text: str) -> np.ndarray:
#         return _normalized(np.asarray([self._get_model().embed_query(text)]))[0]


class FakeEmbedder:
    """Deterministic lexical vectors with simple plural normalization."""

    _STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "how", "in", "is", "it", "many", "of", "on", "or", "the", "to",
        "was", "what", "when", "where", "which", "with",
    }

    def __init__(self, dimensions: int = 4096):
        self.dimensions = dimensions
        self.embedding_model = f"fake-{dimensions}"

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.casefold()):
            if token in self._STOPWORDS:
                continue
            if len(token) > 4 and token.endswith("ies"):
                token = token[:-3] + "y"
            elif len(token) > 3 and token.endswith("s"):
                token = token[:-1]
            index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") % self.dimensions
            vector[index] += 1.0
        return _normalized(vector)[0]

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        return np.stack([self._embed(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)
