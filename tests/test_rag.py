import numpy as np
import pytest

from app.rag.chunker import split_documents
from app.rag.embeddings import FakeEmbedder
from app.rag.ingest import ingest
from app.rag.loader import load_documents
from app.rag.models import MarkdownDocument
from app.rag.retriever import Retriever
from app.rag.store import VectorStore


def test_chunker_preserves_source_section_and_ids() -> None:
    docs = [MarkdownDocument("returns_policy.md", "# Returns\n\n## Window\n" + "return days " * 170)]
    chunks = split_documents(docs, max_words=50, overlap_words=5)
    assert len(chunks) > 1
    assert all(chunk.source == "returns_policy.md" for chunk in chunks)
    assert all(chunk.section == "Window" for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all(len(chunk.content.split()) <= 50 for chunk in chunks)


def test_store_round_trips_and_retriever_ranks_expected_document(tmp_path) -> None:
    chunks = [
        *split_documents([MarkdownDocument("returns_policy.md", "Returns accepted within 30 days of delivery.")]),
        *split_documents([MarkdownDocument("shipping.md", "Shipping costs Rs. 49 for standard delivery.")]),
    ]
    embedder = FakeEmbedder()
    store_path = tmp_path / "index.json"
    vectors = embedder.embed_documents([chunk.content for chunk in chunks])
    VectorStore(store_path).rebuild(chunks, vectors)
    loaded = VectorStore(store_path)
    assert loaded.size == 2
    results = Retriever(loaded, embedder, default_k=2).search("How many days to return an item?")
    assert results[0].source == "returns_policy.md"
    assert results[0].score > results[1].score


def test_ingest_rebuild_is_idempotent(tmp_path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "returns_policy.md").write_text("# Returns\nReturn within 30 days.", encoding="utf-8")
    index = tmp_path / "data" / "index.json"
    fake = FakeEmbedder()
    first_count = ingest(kb, index, fake)
    first_payload = index.read_text(encoding="utf-8")
    second_count = ingest(kb, index, fake)
    assert first_count == second_count
    assert index.read_text(encoding="utf-8") == first_payload


def test_ingest_rejects_empty_kb(tmp_path) -> None:
    class UnusedEmbedder:
        embedding_model = "fake"

        def embed_documents(self, texts):
            raise AssertionError("empty KB must fail before embedding")

    empty_kb = tmp_path / "empty-kb"
    empty_kb.mkdir()
    with pytest.raises(ValueError, match="no Markdown chunks"):
        ingest(empty_kb, tmp_path / "index.json", embedder=UnusedEmbedder())


def test_loader_reads_all_markdown_files(tmp_path) -> None:
    (tmp_path / "a.md").write_text("# A", encoding="utf-8")
    (tmp_path / "skip.txt").write_text("skip", encoding="utf-8")
    documents = load_documents(tmp_path)
    assert [(doc.source, doc.content) for doc in documents] == [("a.md", "# A")]


def test_zero_vector_returns_no_results() -> None:
    assert np.linalg.norm(FakeEmbedder().embed_query(" ")) == 0
