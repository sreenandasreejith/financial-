"""
Vector Database Layer.

Thin wrapper around a local, persistent ChromaDB collection used to store
document chunk embeddings and retrieve the most relevant chunks for a
given question.
"""
import uuid
from typing import Dict, List, Optional

import chromadb

from backend.config import CHROMA_DIR, COLLECTION_NAME


class VectorStore:
    def __init__(self, persist_dir: str = CHROMA_DIR, collection_name: str = COLLECTION_NAME):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(
        self,
        chunks: List[str],
        embeddings: List[List[float]],
        source: str,
        extra_metadata: Optional[Dict] = None,
    ) -> List[str]:
        """
        Add chunks + their embeddings to the collection.

        Args:
            chunks: List of chunk text strings.
            embeddings: Matching list of embedding vectors.
            source: Filename/identifier of the source document.
            extra_metadata: Optional extra metadata merged into every chunk record.

        Returns:
            The list of generated chunk IDs.
        """
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = []
        for i in range(len(chunks)):
            meta = {"source": source, "chunk_index": i}
            if extra_metadata:
                meta.update(extra_metadata)
            metadatas.append(meta)

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        return ids

    def query(self, query_embedding: List[float], top_k: int = 4) -> List[Dict]:
        """
        Retrieve the top_k most relevant chunks for a query embedding.

        Returns:
            List of dicts with keys: text, source, chunk_index, distance.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        hits = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source"),
                    "chunk_index": meta.get("chunk_index"),
                    "distance": dist,
                }
            )
        return hits

    def document_count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        """Delete all chunks currently stored (useful when switching documents)."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(name=self.collection.name)
