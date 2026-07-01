"""Configuration for the SHL Assessment Recommender."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME: str = os.getenv("MODEL_NAME", "gemini-2.0-flash")

# --- Retrieval ---
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
BM25_K1: float = 1.5
BM25_B: float = 0.75
HYBRID_TOP_K: int = 20          # candidates from hybrid retrieval
RERANK_TOP_K: int = 10          # final candidates after reranking
RRF_K: int = 60                 # reciprocal-rank-fusion constant

# --- Agent ---
MAX_RECOMMENDATIONS: int = 10
MIN_RECOMMENDATIONS: int = 1
MAX_TURNS: int = 8              # total user+assistant turns allowed

# --- Paths ---
BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG_PATH: str = os.path.join(BASE_DIR, "data", "data.json")
CACHE_DIR: str = os.path.join(BASE_DIR, "data", "cache")
FAISS_INDEX_PATH: str = os.path.join(CACHE_DIR, "faiss.index")
BM25_PATH: str = os.path.join(CACHE_DIR, "bm25.pkl")
CATALOG_PICKLE_PATH: str = os.path.join(CACHE_DIR, "catalog.pkl")
EMBEDDINGS_PATH: str = os.path.join(CACHE_DIR, "embeddings.npy")
