"""
Central configuration for the Financial Document RAG Assistant.
All values can be overridden via environment variables (see .env.example).
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM (Groq Cloud) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# --- Embeddings ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# --- Vector DB (ChromaDB, local persistent) ---
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "financial_documents")

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# --- Retrieval ---
TOP_K = int(os.getenv("TOP_K", "4"))
