"""Text preprocessing utilities for legal documents."""

import re
import unicodedata
from typing import List


def clean_legal_text(text: str) -> str:
    """Clean and normalize legal document text."""
    # Normalize unicode
    text = unicodedata.normalize("NFKD", text)

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Normalize legal citation formats
    text = re.sub(r"(\d+)\s*\.\s*(\d+)", r"\1.\2", text)

    # Remove page numbers and headers
    text = re.sub(r"Page\s+\d+\s+of\s+\d+", "", text, flags=re.IGNORECASE)

    # Normalize section references
    text = re.sub(r"[Ss]ec(?:tion)?\.?\s*(\d+)", r"Section \1", text)

    return text.strip()


def extract_ipc_sections(text: str) -> List[str]:
    """Extract IPC section references from text."""
    patterns = [
        r"(?:IPC|I\.P\.C\.)\s*(?:Section\s*)?(\d+[A-Z]?)",
        r"[Ss]ection\s+(\d+[A-Z]?)\s+(?:of\s+)?(?:the\s+)?(?:Indian\s+)?(?:Penal\s+)?(?:Code)?",
        r"u/s\s*(\d+[A-Z]?)",
    ]

    sections = set()
    for pattern in patterns:
        matches = re.findall(pattern, text)
        sections.update(matches)

    return sorted(sections)


def truncate_text(text: str, max_length: int = 512, tokenizer=None) -> str:
    """Truncate text to max token length."""
    if tokenizer:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
            return tokenizer.decode(tokens)
    return text[:max_length * 4]  # rough char estimate


def split_sentences(text: str) -> List[str]:
    """Split text into sentences (handles legal abbreviations)."""
    # Protect common legal abbreviations
    text = re.sub(r"(?<=[A-Z])\.(?=[A-Z])", "<DOT>", text)
    text = re.sub(r"(?:vs|Mr|Mrs|Dr|Sr|Jr|etc|i\.e|e\.g)\.", lambda m: m.group().replace(".", "<DOT>"), text)

    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.replace("<DOT>", ".").strip() for s in sentences if s.strip()]

    return sentences
