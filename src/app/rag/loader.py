"""Load Markdown documents from the knowledge base directory."""

from pathlib import Path

from app.rag.models import MarkdownDocument


def load_documents(kb_dir: str | Path) -> list[MarkdownDocument]:
    directory = Path(kb_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {directory}")
    return [
        MarkdownDocument(source=path.name, content=path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.md"))
    ]
