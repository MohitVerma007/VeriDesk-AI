"""Split Markdown documents by headings and then by a bounded word count."""

import re

from app.rag.models import MarkdownDocument, StoredChunk

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_WORD = re.compile(r"\S+")


def split_documents(
    documents: list[MarkdownDocument], max_words: int = 140, overlap_words: int = 20
) -> list[StoredChunk]:
    if max_words < 1 or overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("Require max_words > overlap_words >= 0")
    chunks: list[StoredChunk] = []
    for document in documents:
        section = "Document"
        section_lines: list[str] = []
        section_number = 0

        def emit() -> None:
            nonlocal section_number
            text = "\n".join(section_lines).strip()
            if not text:
                return
            words = _WORD.findall(text)
            step = max_words - overlap_words
            for start in range(0, len(words), step):
                part = " ".join(words[start : start + max_words])
                if not part:
                    break
                chunk_id = f"{document.source}::{section_number:03d}"
                chunks.append(
                    StoredChunk(
                        content=part,
                        source=document.source,
                        section=section,
                        chunk_id=chunk_id,
                    )
                )
                section_number += 1
                if start + max_words >= len(words):
                    break

        for line in document.content.splitlines():
            heading = _HEADING.match(line)
            if heading:
                emit()
                section = heading.group(2)
                section_lines = []
            else:
                section_lines.append(line)
        emit()
    return chunks
