"""Embedding interface with local Hugging Face and deterministic test backends."""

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


class HFEmbedder:
    def __init__(self, model: object | None = None, config: Settings = settings):
        self._model = model
        self._config = config
        self._model_lock = Lock()

    def _get_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = create_embedding_model(self._config)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        budget = RequestBudget(self._config.request_budget_seconds)
        vectors = run_with_retries(
            lambda _timeout: self._get_model().embed_documents(list(texts)),
            operation_name="Embedding documents",
            timeout_seconds=self._config.embedding_timeout_seconds,
            budget=budget,
            config=self._config,
        )
        return _normalized(np.asarray(vectors))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalized(np.asarray([self._get_model().embed_query(text)]))[0]


class FakeEmbedder:
    """Deterministic lexical vectors with simple plural normalization."""

    _STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "how", "in", "is", "it", "many", "of", "on", "or", "the", "to",
        "was", "what", "when", "where", "which", "with",
    }

    def __init__(self, dimensions: int = 4096):
        self.dimensions = dimensions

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
