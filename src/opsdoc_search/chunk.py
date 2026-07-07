from __future__ import annotations

import re
from dataclasses import dataclass

WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    token_count: int
    page_number: int | None = None
    heading: str | None = None
    section_path: str | None = None


def chunk_text(
    text: str,
    chunk_words: int = 180,
    overlap_words: int = 30,
    *,
    page_number: int | None = None,
    heading: str | None = None,
    section_path: str | None = None,
    start_index: int = 0,
) -> list[Chunk]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0:
        raise ValueError("overlap_words cannot be negative")
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    words = WORD_RE.findall(text.strip())
    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0
    step = chunk_words - overlap_words
    while start < len(words):
        window = words[start : start + chunk_words]
        chunks.append(
            Chunk(
                index=start_index + len(chunks),
                text=" ".join(window),
                token_count=len(window),
                page_number=page_number,
                heading=heading,
                section_path=section_path,
            )
        )
        if start + chunk_words >= len(words):
            break
        start += step
    return chunks
