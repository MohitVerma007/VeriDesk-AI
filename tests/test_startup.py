import numpy as np

from app import startup
from app.config import settings
from app.rag.models import StoredChunk
from app.rag.store import VectorStore


def test_prepare_index_ingests_when_missing_and_validates(monkeypatch, tmp_path) -> None:
    index = tmp_path / "kb_index.json"
    monkeypatch.setattr(startup, "INDEX_PATH", index)
    calls = []

    def fake_ingest():
        calls.append(True)
        VectorStore(index).rebuild(
            [StoredChunk("Return policy", "returns_policy.md", "Returns", "chunk-1")],
            np.ones((1, settings.embedding_dimension), dtype=np.float32),
            embedding_model=settings.embedding_model,
        )

    monkeypatch.setattr(startup, "ingest", fake_ingest)
    startup.prepare_index()
    startup.prepare_index()
    assert calls == [True]
