"""Document chunking strategies for legal texts."""

import re
import logging
from typing import List, Dict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A chunk of text with metadata."""
    content: str
    metadata: Dict = field(default_factory=dict)
    chunk_id: str = ""
    start_char: int = 0
    end_char: int = 0


class RecursiveChunker:
    """
    Recursive text chunker optimized for legal documents.
    
    Splits on section boundaries first, then paragraphs, then sentences,
    with configurable overlap for context preservation.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_size: int = 50,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

        # Legal document separators (ordered by priority)
        self.separators = [
            r"\n\s*(?:SECTION|Section|Art\.|Article)\s+\d+",  # Section headers
            r"\n\s*(?:\d+\.)\s+",        # Numbered paragraphs
            r"\n\s*(?:[a-z]\))\s+",      # Lettered sub-clauses
            r"\n\n+",                    # Double newlines
            r"\n",                       # Single newlines
            r"(?<=[.!?])\s+",           # Sentence boundaries
            r"\s+",                      # Word boundaries
        ]

    def chunk_document(
        self,
        text: str,
        metadata: Dict = None,
    ) -> List[Chunk]:
        """
        Chunk a legal document into overlapping segments.
        
        Args:
            text: Full document text
            metadata: Document-level metadata to attach to each chunk
        """
        metadata = metadata or {}
        chunks = self._recursive_split(text, 0)

        result = []
        for i, chunk in enumerate(chunks):
            chunk.metadata.update(metadata)
            chunk.metadata["chunk_index"] = i
            chunk.metadata["total_chunks"] = len(chunks)
            chunk.chunk_id = f"{metadata.get('doc_id', 'doc')}_{i}"
            result.append(chunk)

        return result

    def _recursive_split(self, text: str, separator_idx: int) -> List[Chunk]:
        """Recursively split text using separator hierarchy."""
        if len(text) <= self.chunk_size:
            if len(text) >= self.min_chunk_size:
                return [Chunk(content=text.strip())]
            return []

        if separator_idx >= len(self.separators):
            # Fall back to hard split at chunk_size
            return self._hard_split(text)

        pattern = self.separators[separator_idx]
        parts = re.split(pattern, text)
        parts = [p for p in parts if p and p.strip()]

        if len(parts) <= 1:
            return self._recursive_split(text, separator_idx + 1)

        chunks = []
        current = ""

        for part in parts:
            if len(current) + len(part) <= self.chunk_size:
                current += part
            else:
                if current.strip():
                    chunks.append(Chunk(content=current.strip()))
                current = part

        if current.strip() and len(current.strip()) >= self.min_chunk_size:
            chunks.append(Chunk(content=current.strip()))

        # Add overlap between consecutive chunks
        if self.chunk_overlap > 0:
            chunks = self._add_overlap(chunks)

        # Recursively split any chunks that are still too large
        final = []
        for chunk in chunks:
            if len(chunk.content) > self.chunk_size:
                final.extend(self._recursive_split(chunk.content, separator_idx + 1))
            else:
                final.append(chunk)

        return final

    def _hard_split(self, text: str) -> List[Chunk]:
        """Hard split at chunk_size boundaries."""
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            segment = text[i:i + self.chunk_size].strip()
            if len(segment) >= self.min_chunk_size:
                chunks.append(Chunk(
                    content=segment,
                    start_char=i,
                    end_char=i + len(segment),
                ))
        return chunks

    def _add_overlap(self, chunks: List[Chunk]) -> List[Chunk]:
        """Add overlapping context between consecutive chunks."""
        if len(chunks) <= 1:
            return chunks

        result = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_text = chunks[i - 1].content
            overlap = prev_text[-self.chunk_overlap:] if len(prev_text) > self.chunk_overlap else prev_text
            overlapped = overlap + " " + chunks[i].content
            result.append(Chunk(content=overlapped.strip()))

        return result
