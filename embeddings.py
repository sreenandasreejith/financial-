"""
Embeddings Layer.

Wraps a local sentence-transformers model so embeddings can be generated
entirely offline (no external API calls / cost) once the model weights
are downloaded the first time.
"""
from typing import List

from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL

_model_cache = {}


def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load (and cache) the sentence-transformers embedding model."""
    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def embed_texts(texts: List[str], model_name: str = EMBEDDING_MODEL) -> List[List[float]]:
    """Generate embedding vectors for a list of text chunks."""
    model = get_embedding_model(model_name)
    vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return vectors.tolist()


def embed_query(query: str, model_name: str = EMBEDDING_MODEL) -> List[float]:
    """Generate an embedding vector for a single query string."""
    return embed_texts([query], model_name=model_name)[0]
