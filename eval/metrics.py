"""Document-level retrieval metrics computed from ranked chunks."""

from collections.abc import Sequence
from typing import Any


def _source(chunk: Any) -> str:
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, dict):
        return str(chunk["source"])
    return str(chunk.source)


def recall_at_k(
    expected_documents: Sequence[str], retrieved_chunks: Sequence[Any], k: int
) -> float:
    if not expected_documents:
        return 0.0
    retrieved_sources = {_source(chunk) for chunk in retrieved_chunks[:k]}
    return len(set(expected_documents) & retrieved_sources) / len(set(expected_documents))


def hit_at_k(
    expected_documents: Sequence[str], retrieved_chunks: Sequence[Any], k: int
) -> float:
    if not expected_documents:
        return 0.0
    retrieved_sources = {_source(chunk) for chunk in retrieved_chunks[:k]}
    return float(bool(set(expected_documents) & retrieved_sources))
