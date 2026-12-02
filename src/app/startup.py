"""Prepare and validate the local vector index before serving requests."""

import os

from app.config import settings
from app.rag.ingest import INDEX_PATH, ingest
from app.rag.store import VectorStore


def prepare_index() -> None:
    if not INDEX_PATH.is_file():
        print("Vector index is missing; creating it from kb/.", flush=True)
        ingest()
    store = VectorStore(
        INDEX_PATH,
        embedding_model=settings.embedding_model,
        dimension=settings.embedding_dimension,
    )
    if store.size == 0:
        raise RuntimeError("Vector index is empty; add KB documents and rebuild it")


def main() -> None:
    prepare_index()
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
