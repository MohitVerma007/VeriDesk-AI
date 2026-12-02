"""Data models shared by the RAG components."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MarkdownDocument:
    source: str
    content: str


@dataclass(frozen=True)
class RetrievedChunk:
    content: str
    source: str
    section: str
    chunk_id: str
    score: float

    def to_dict(self) -> dict[str, str | float]:
        return {
            "content": self.content,
            "source": self.source,
            "section": self.section,
            "chunk_id": self.chunk_id,
            "score": self.score,
        }


@dataclass(frozen=True)
class StoredChunk:
    content: str
    source: str
    section: str
    chunk_id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "content": self.content,
            "source": self.source,
            "section": self.section,
            "chunk_id": self.chunk_id,
        }
