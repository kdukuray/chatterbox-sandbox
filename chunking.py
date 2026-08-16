"""Sentence-aware text chunking shared by app.py and batch_generate.py.

Chatterbox degrades on long inputs (it was tuned for utterance-length text),
so we split scripts into sentence groups of at most `max_chars` characters,
generate each group separately, and concatenate the audio.
"""

import re

# Practical sweet spot for Chatterbox quality/stability on one utterance.
DEFAULT_MAX_CHARS = 280

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    return [s for s in _SENTENCE_END.split(text) if s]


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split text into sentence groups no longer than max_chars.

    A single sentence longer than max_chars is further split on commas as a
    last resort, then hard-split if still too long.
    """
    chunks: list[str] = []
    current = ""
    for sentence in split_sentences(text):
        pieces = [sentence]
        if len(sentence) > max_chars:
            pieces = _split_long_sentence(sentence, max_chars)
        for piece in pieces:
            if current and len(current) + 1 + len(piece) > max_chars:
                chunks.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for clause in re.split(r"(?<=,)\s+", sentence):
        while len(clause) > max_chars:  # pathological run-on: hard split
            parts.append(clause[:max_chars])
            clause = clause[max_chars:]
        if current and len(current) + 1 + len(clause) > max_chars:
            parts.append(current)
            current = clause
        else:
            current = f"{current} {clause}".strip()
    if current:
        parts.append(current)
    return parts
