"""Small JSON-persisted NumPy vector store."""

import json
from pathlib import Path

import numpy as np

from app.rag.models import RetrievedChunk, StoredChunk


class VectorStore:
    def __init__(
        self,
        path: str | Path,
        *,
        embedding_model: str | None = None,
        dimension: int | None = None,
    ):
        self.path = Path(path)
        self.embedding_model = embedding_model
        self.dimension = dimension
        self._chunks: list[StoredChunk] = []
        self._vectors = np.empty((0, 0), dtype=np.float32)
        if self.path.exists():
            self._read()

    @property
    def size(self) -> int:
        return len(self._chunks)

    def rebuild(
        self,
        chunks: list[StoredChunk],
        vectors: np.ndarray,
        *,
        embedding_model: str = "unspecified",
    ) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Each chunk must have one embedding vector")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self._vectors = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)
        self._chunks = list(chunks)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": {
                "embedding_model": embedding_model,
                "dimension": int(matrix.shape[1]),
            },
            "chunks": [chunk.to_dict() for chunk in self._chunks],
            "vectors": self._vectors.tolist(),
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def search(self, query_vector: np.ndarray, k: int) -> list[RetrievedChunk]:
        if not self._chunks or k <= 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0 or query.size != self._vectors.shape[1]:
            return []
        scores = self._vectors @ (query / query_norm)
        indices = np.argsort(-scores, kind="stable")[:k]
        return [
            RetrievedChunk(**self._chunks[int(index)].to_dict(), score=float(scores[index]))
            for index in indices
        ]

    def _read(self) -> None:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        metadata = payload.get("metadata")
        if self.embedding_model is not None or self.dimension is not None:
            if not isinstance(metadata, dict):
                self._raise_index_mismatch("the index has no embedding metadata")
            if (
                self.embedding_model is not None
                and metadata.get("embedding_model") != self.embedding_model
            ):
                self._raise_index_mismatch(
                    f"the index uses {metadata.get('embedding_model')!r}, "
                    f"configured model is {self.embedding_model!r}"
                )
            if self.dimension is not None and metadata.get("dimension") != self.dimension:
                self._raise_index_mismatch(
                    f"the index dimension is {metadata.get('dimension')!r}, "
                    f"configured dimension is {self.dimension}"
                )
        self._chunks = [StoredChunk(**item) for item in payload["chunks"]]
        matrix = np.asarray(payload["vectors"], dtype=np.float32)
        self._vectors = matrix.reshape((0, 0)) if not self._chunks else matrix
        if metadata is not None and metadata.get("dimension") != self._vectors.shape[1]:
            self._raise_index_mismatch("the stored vector width differs from its metadata")

    @staticmethod
    def _raise_index_mismatch(reason: str) -> None:
        raise ValueError(
            "Vector index is incompatible with the configured embedding model: "
            f"{reason}. Rebuild it with `python -m app.rag.ingest`."
        )
