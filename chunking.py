"""
Chunking Layer.

Splits extracted document text into overlapping chunks that are small
enough for good embedding/retrieval quality, using LangChain's
RecursiveCharacterTextSplitter (splits on paragraph -> line -> word
boundaries where possible, which works well for statements/invoices
that contain line-item tables).
"""
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split raw text into overlapping chunks.

    Args:
        text: The full extracted document text.
        chunk_size: Max characters per chunk.
        chunk_overlap: Characters shared between consecutive chunks
                        (helps preserve context across chunk boundaries,
                        e.g. a line item split across two chunks).

    Returns:
        List of text chunks (empty chunks are filtered out).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [c.strip() for c in chunks if c.strip()]
