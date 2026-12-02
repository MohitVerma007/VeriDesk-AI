"""Build or rebuild the local vector index from kb/*.md."""

from pathlib import Path

from app.config import settings
from app.rag.chunker import split_documents
from app.rag.embeddings import GeminiEmbedder
from app.rag.loader import load_documents
from app.rag.store import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
KB_DIR = PROJECT_ROOT / "kb"
INDEX_PATH = PROJECT_ROOT / "data" / "kb_index.json"


def ingest(
    kb_dir: str | Path = KB_DIR,
    index_path: str | Path = INDEX_PATH,
    embedder: GeminiEmbedder | None = None,
) -> int:
    documents = load_documents(kb_dir)
    chunks = split_documents(
        documents,
        max_words=settings.chunk_word_limit,
        overlap_words=settings.chunk_overlap_words,
    )
    if not chunks:
        raise ValueError("Knowledge base contains no Markdown chunks to index")
    model = embedder or GeminiEmbedder()
    vectors = model.embed_documents([chunk.content for chunk in chunks])
    VectorStore(index_path).rebuild(
        chunks, vectors, embedding_model=model.embedding_model
    )
    return len(chunks)


if __name__ == "__main__":
    print(f"Indexed {ingest()} knowledge base chunks")
