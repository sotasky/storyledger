from __future__ import annotations

"""
Chunker for StoryLedger.

Two-level splitting strategy:
1. Detect chapter boundaries via regex (configurable patterns)
2. If chapters are detected, split each chapter into token-sized chunks
3. If no chapters detected, fall back to token-based splitting on full text
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Optional
from storyledger.config import ChunkingConfig

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single processing unit of text."""
    index: int                         # Global chunk index (0-based)
    text: str                          # Raw text content
    chapter_title: Optional[str]       # Chapter title if detected
    chapter_index: Optional[int]       # Chapter index (0-based) if detected
    token_count: int = 0               # Approximate token count


def _estimate_tokens(text: str) -> int:
    """
    Rough token estimation.
    Chinese: ~1.5 chars/token; English: ~4 chars/token.
    Mixed: use a conservative 2 chars/token average.
    """
    return max(1, len(text) // 2)


def _split_by_tokens(text: str, max_tokens: int, overlap_tokens: int = 0) -> list[str]:
    """Split text into segments with at most max_tokens each."""
    chars_per_chunk = max_tokens * 2  # using ~2 chars/token estimate
    overlap_chars = max(0, overlap_tokens * 2)
    chunks = []
    start = 0
    while start < len(text):
        end = start + chars_per_chunk
        # Try to break at a natural boundary (newline) near the limit
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary > start:
                end = boundary + 1
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(text):
            break
        next_start = end - overlap_chars
        start = next_start if next_start > start else end
    return [c for c in chunks if c]


class Chunker:
    """
    Splits novel text into processable chunks.

    Chapter detection is attempted first using config.chapter_patterns.
    Falls back to pure token-based splitting if no chapters are found.
    """

    def __init__(self, config: ChunkingConfig):
        self._config = config
        self._patterns = [re.compile(p) for p in config.chapter_patterns]

    def split(self, text: str) -> list[Chunk]:
        """
        Main entry point. Returns an ordered list of Chunk objects.
        """
        chapters = self._detect_chapters(text)
        if chapters:
            logger.info(f"Detected {len(chapters)} chapters via regex.")
            return self._chunks_from_chapters(chapters)
        else:
            logger.info(
                "No chapters detected by regex — falling back to token-based splitting."
            )
            return self._chunks_from_full_text(text)

    def _detect_chapters(self, text: str) -> list[tuple[str, str]]:
        """
        Attempt to split text into (chapter_title, chapter_text) pairs.
        Returns empty list if no chapters are detected.
        """
        # Build a combined pattern to find all chapter headings
        combined = re.compile(
            r"(?m)^(" + "|".join(p.pattern for p in self._patterns) + r")[^\n]*$"
        )
        matches = list(combined.finditer(text))
        if not matches:
            return []

        chapters = []
        for i, match in enumerate(matches):
            title = match.group(0).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            chapter_text = text[start:end].strip()
            if chapter_text:
                chapters.append((title, chapter_text))

        return chapters

    def _chunks_from_chapters(self, chapters: list[tuple[str, str]]) -> list[Chunk]:
        """Create chunks from detected chapters, splitting large chapters further."""
        chunks = []
        chunk_idx = 0
        for chap_idx, (title, text) in enumerate(chapters):
            segments = _split_by_tokens(
                text,
                self._config.chunk_tokens,
                self._config.overlap_tokens,
            )
            for seg in segments:
                token_count = _estimate_tokens(seg)
                chunks.append(Chunk(
                    index=chunk_idx,
                    text=seg,
                    chapter_title=title,
                    chapter_index=chap_idx,
                    token_count=token_count,
                ))
                chunk_idx += 1
        return chunks

    def _chunks_from_full_text(self, text: str) -> list[Chunk]:
        """Fallback: split full text purely by token count."""
        segments = _split_by_tokens(
            text,
            self._config.chunk_tokens,
            self._config.overlap_tokens,
        )
        return [
            Chunk(
                index=i,
                text=seg,
                chapter_title=None,
                chapter_index=None,
                token_count=_estimate_tokens(seg),
            )
            for i, seg in enumerate(segments)
        ]
