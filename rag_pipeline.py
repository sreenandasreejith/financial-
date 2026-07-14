"""
RAG Pipeline Orchestrator.

Implements the workflow:
  Upload document -> extract text -> chunk data -> generate embeddings ->
  store in vector database -> retrieve relevant context -> generate answer.
"""
import os
from typing import Dict, List

from backend import llm
from backend.chunking import chunk_text
from backend.config import TOP_K
from backend.embeddings import embed_query, embed_texts
from backend.extraction import extract_text
from backend.vectorstore import VectorStore


class RAGPipeline:
    def __init__(self, vector_store: VectorStore = None):
        self.vector_store = vector_store or VectorStore()

    def ingest_document(self, file_path: str) -> Dict:
        """
        Run the full ingestion side of the RAG workflow for one document:
        extract -> chunk -> embed -> store.

        Returns:
            dict summary: {source, num_chunks, chunk_ids}
        """
        source = os.path.basename(file_path)

        text = extract_text(file_path)
        chunks = chunk_text(text)

        if not chunks:
            raise ValueError("Document produced no usable text chunks.")

        embeddings = embed_texts(chunks)
        chunk_ids = self.vector_store.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
            source=source,
        )

        return {
            "source": source,
            "num_chunks": len(chunks),
            "chunk_ids": chunk_ids,
        }

    def retrieve(self, question: str, top_k: int = TOP_K) -> List[Dict]:
        """Embed the question and retrieve the most relevant stored chunks."""
        query_embedding = embed_query(question)
        return self.vector_store.query(query_embedding, top_k=top_k)

    def ask(self, question: str, top_k: int = TOP_K) -> Dict:
        """
        Full query side of the RAG workflow: retrieve -> generate answer.

        Returns:
            dict: {answer, sources}
        """
        retrieved_chunks = self.retrieve(question, top_k=top_k)
        answer = llm.generate_answer(question, retrieved_chunks)
        return {
            "answer": answer,
            "sources": retrieved_chunks,
        }
