"""Pre-build all indexes for fast cold starts.

Run this script before deployment:
    python -m scripts.build_index

It will create:
    data/cache/catalog.pkl    — pickled catalog
    data/cache/bm25.pkl       — BM25 index
    data/cache/faiss.index    — FAISS index
    data/cache/embeddings.npy — embedding vectors
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.catalog import CatalogStore
from app.retrieval import HybridRetriever


def main():
    print("Building indexes...")
    start = time.time()

    print("  [1/2] Loading catalog...")
    catalog = CatalogStore.get_instance()
    print(f"         Loaded {len(catalog.assessments)} assessments")

    print("  [2/2] Building BM25 + FAISS indexes...")
    retriever = HybridRetriever.get_instance()

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  Cache dir: {os.path.abspath('data/cache/')}")

    # Quick sanity check
    from app.models import ConversationState
    results = retriever.search("Java developer mid-level", ConversationState(
        role="Java developer", skills=["java"], seniority="mid-level"
    ))
    print(f"\n  Sanity check: 'Java developer mid-level' -> {len(results)} results")
    for r in results[:5]:
        print(f"    - {r.name} [{r.test_type}]")


if __name__ == "__main__":
    main()
