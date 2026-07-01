"""Hybrid retrieval: BM25 + FAISS + Reciprocal Rank Fusion + reranking.

Pipeline:
    query  ──►  BM25 top-K  ─┐
                              ├──► RRF merge ──► rerank ──► final top-N
    query  ──►  FAISS top-K ─┘
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod

import numpy as np

from app.catalog import Assessment, CatalogStore
from app.config import (
    BM25_B,
    BM25_K1,
    BM25_PATH,
    CACHE_DIR,
    EMBEDDINGS_PATH,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    HYBRID_TOP_K,
    RERANK_TOP_K,
    RRF_K,
)
from app.models import ConversationState


class BaseRetriever(ABC):
    """Abstract interface for retrievers."""
    @abstractmethod
    def search(self, query: str, state: Optional[ConversationState] = None, top_k: int = HYBRID_TOP_K) -> List[Assessment]:
        pass

class HybridRetriever(BaseRetriever):
    """Hybrid BM25 + FAISS retriever with RRF fusion and reranking."""

    _instance: Optional["HybridRetriever"] = None

    def __init__(self) -> None:
        self.catalog: Optional[CatalogStore] = None
        self.bm25 = None
        self.faiss_index = None
        self.embedder = None
        self._tokenized_corpus: List[List[str]] = []

    @classmethod
    def get_instance(cls) -> "HybridRetriever":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.initialize()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Load or build all indexes."""
        self.catalog = CatalogStore.get_instance()
        self._load_or_build_bm25()
        self._load_or_build_faiss()

    def _load_or_build_bm25(self) -> None:
        from rank_bm25 import BM25Okapi

        if os.path.exists(BM25_PATH):
            with open(BM25_PATH, "rb") as f:
                self.bm25, self._tokenized_corpus = pickle.load(f)
        else:
            texts = self.catalog.get_all_search_texts()
            self._tokenized_corpus = [self._tokenize(t) for t in texts]
            self.bm25 = BM25Okapi(
                self._tokenized_corpus, k1=BM25_K1, b=BM25_B
            )
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(BM25_PATH, "wb") as f:
                pickle.dump((self.bm25, self._tokenized_corpus), f)

    def _load_or_build_faiss(self) -> None:
        import faiss

        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(EMBEDDINGS_PATH):
            self.faiss_index = faiss.read_index(FAISS_INDEX_PATH)
            self._load_embedder()
        else:
            self._load_embedder()
            texts = self.catalog.get_all_search_texts()
            embeddings = self.embedder.encode(
                texts, show_progress_bar=False, normalize_embeddings=True
            )
            dim = embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dim)  # inner-product (cosine)
            self.faiss_index.add(embeddings.astype(np.float32))

            os.makedirs(CACHE_DIR, exist_ok=True)
            faiss.write_index(self.faiss_index, FAISS_INDEX_PATH)
            np.save(EMBEDDINGS_PATH, embeddings)

    def _load_embedder(self) -> None:
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(EMBEDDING_MODEL)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple whitespace + lowercase tokenizer for BM25."""
        return text.lower().split()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        state: Optional[ConversationState] = None,
        top_k: int = HYBRID_TOP_K,
    ) -> List[Assessment]:
        """Run hybrid search and return ranked assessments."""
        bm25_ranking = self._bm25_search(query, top_k)
        faiss_ranking = self._faiss_search(query, top_k)
        merged = self._rrf_merge(bm25_ranking, faiss_ranking)

        # Get Assessment objects in merged order
        assessments = self.catalog.assessments
        ranked = [assessments[idx] for idx in merged[:top_k]]

        # Apply reranking if we have state
        if state:
            ranked = self._rerank(ranked, state)

        return ranked[:RERANK_TOP_K]

    def _bm25_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        """Return (index, score) pairs from BM25."""
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def _faiss_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        """Return (index, score) pairs from FAISS."""
        self._load_embedder()
        q_emb = self.embedder.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        scores, indices = self.faiss_index.search(q_emb, top_k)
        return [
            (int(indices[0][i]), float(scores[0][i]))
            for i in range(len(indices[0]))
            if indices[0][i] != -1
        ]

    def _rrf_merge(
        self,
        bm25_results: List[Tuple[int, float]],
        faiss_results: List[Tuple[int, float]],
    ) -> List[int]:
        """Reciprocal Rank Fusion to combine two rankings."""
        rrf_scores: Dict[int, float] = {}

        for rank, (idx, _) in enumerate(bm25_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        for rank, (idx, _) in enumerate(faiss_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        # Sort by RRF score descending
        sorted_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        return sorted_indices

    # ------------------------------------------------------------------
    # Reranking
    # ------------------------------------------------------------------

    def _rerank(
        self, candidates: List[Assessment], state: ConversationState
    ) -> List[Assessment]:
        """Simple rule-based reranking: boost candidates matching constraints."""
        scored: List[Tuple[float, Assessment]] = []

        for a in candidates:
            score = 0.0
            name_lower = a.name.lower()
            desc_lower = a.description.lower()
            combined = name_lower + " " + desc_lower

            # +3 for each matching skill
            for skill in state.skills:
                if skill.lower() in combined:
                    score += 3.0

            # +3 for role match
            if state.role:
                role_words = state.role.lower().split()
                for w in role_words:
                    if len(w) > 2 and w in combined:
                        score += 3.0

            # +1 for seniority / job level match
            if state.seniority:
                level_map = _seniority_to_levels(state.seniority)
                for lvl in level_map:
                    if lvl in [jl.lower() for jl in a.job_levels]:
                        score += 1.0
                        break
            
            # +1 for language match
            if state.language and state.language.lower() in [l.lower() for l in a.languages]:
                score += 1.0
                
            # +1 for remote match
            if state.remote and state.remote.lower() == a.remote.lower():
                score += 1.0

            # +2 for matching assessment type
            if state.assessment_types:
                for atype in state.assessment_types:
                    for key in a.keys:
                        if atype.lower() in key.lower():
                            score += 2.0

            # -5 for excluded types
            if state.excluded_types:
                for etype in state.excluded_types:
                    for key in a.keys:
                        if etype.lower() in key.lower():
                            score -= 5.0

            scored.append((score, a))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in scored]


def _seniority_to_levels(seniority: str) -> List[str]:
    """Map user-described seniority to SHL job level names."""
    s = seniority.lower()
    if any(w in s for w in ["entry", "junior", "fresher", "intern", "0-1", "0-2"]):
        return ["entry-level", "graduate"]
    if any(w in s for w in ["graduate", "campus"]):
        return ["graduate", "entry-level"]
    if any(w in s for w in ["mid", "3-5", "4-6", "2-5", "intermediate"]):
        return ["mid-professional", "professional individual contributor"]
    if any(w in s for w in ["senior", "lead", "5-10", "6-10", "principal", "staff"]):
        return ["mid-professional", "professional individual contributor", "manager"]
    if any(w in s for w in ["manager", "management"]):
        return ["manager", "front line manager", "supervisor"]
    if any(w in s for w in ["director", "vp", "head"]):
        return ["director", "executive", "manager"]
    if any(w in s for w in ["executive", "c-level", "ceo", "cto", "cfo"]):
        return ["executive", "director"]
    # General fallback
    return ["general population", "mid-professional"]
