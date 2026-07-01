"""Catalog loading, lookup, and test-type mapping.

Provides the CatalogStore singleton that all other modules use to access
assessment data.  Every URL returned to the user is validated against
this store so hallucinated products can never leak out.
"""

from __future__ import annotations

import json
import os
import pickle
from typing import Dict, List, Optional

from app.config import CATALOG_PATH, CATALOG_PICKLE_PATH, CACHE_DIR


# Map the catalog's `keys` array values → single-letter test_type codes
KEYS_TO_CODE: Dict[str, str] = {
    "Knowledge & Skills":            "K",
    "Personality & Behavior":        "P",
    "Ability & Aptitude":            "A",
    "Simulations":                   "S",
    "Competencies":                  "C",
    "Biodata & Situational Judgment": "B",
    "Development & 360":             "D",
    "Assessment Exercises":          "E",
}

CODE_TO_KEYS: Dict[str, str] = {v: k for k, v in KEYS_TO_CODE.items()}


class Assessment:
    """Lightweight wrapper around a single catalog item."""

    __slots__ = (
        "entity_id", "name", "link", "job_levels", "languages",
        "duration", "remote", "adaptive", "description", "keys",
        "test_type", "search_text",
    )

    def __init__(self, raw: dict) -> None:
        self.entity_id: str = raw["entity_id"]
        self.name: str = raw["name"]
        self.link: str = raw["link"]
        self.job_levels: List[str] = raw.get("job_levels", [])
        self.languages: List[str] = raw.get("languages", [])
        self.duration: str = raw.get("duration", "")
        self.remote: str = raw.get("remote", "")
        self.adaptive: str = raw.get("adaptive", "")
        self.description: str = raw.get("description", "")
        self.keys: List[str] = raw.get("keys", [])

        # Primary test_type is the first key mapped to a code
        self.test_type: str = self._map_test_type()

        # Pre-built text for embedding / BM25 indexing
        self.search_text: str = self._build_search_text()

    def _map_test_type(self) -> str:
        """Return the single-letter code for the primary assessment category."""
        for key in self.keys:
            code = KEYS_TO_CODE.get(key)
            if code:
                return code
        return "K"  # default fallback

    def _build_search_text(self) -> str:
        """Concatenate fields into a single search string."""
        parts = [
            self.name,
            self.description,
            f"Categories: {', '.join(self.keys)}",
            f"Job levels: {', '.join(self.job_levels)}",
        ]
        if self.duration:
            parts.append(f"Duration: {self.duration}")
        if self.languages:
            parts.append(f"Languages: {', '.join(self.languages)}")
        return ". ".join(parts)

    def to_recommendation(self) -> dict:
        """Return the dict matching the API Recommendation schema."""
        return {
            "name": self.name,
            "url": self.link,
            "test_type": self.test_type,
        }


class CatalogStore:
    """Singleton catalog store.  Loaded once at startup."""

    _instance: Optional["CatalogStore"] = None

    def __init__(self) -> None:
        self.assessments: List[Assessment] = []
        self._by_name: Dict[str, Assessment] = {}
        self._by_id: Dict[str, Assessment] = {}
        self._by_url: Dict[str, Assessment] = {}

    @classmethod
    def get_instance(cls) -> "CatalogStore":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.load()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (useful for tests)."""
        cls._instance = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load from pickle cache if available, else from raw JSON."""
        if os.path.exists(CATALOG_PICKLE_PATH):
            with open(CATALOG_PICKLE_PATH, "rb") as f:
                self.assessments = pickle.load(f)
        else:
            self._load_from_json()
            self._save_cache()

        self._build_indexes()

    def _load_from_json(self) -> None:
        with open(CATALOG_PATH, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        self.assessments = [Assessment(item) for item in raw_data]

    def _save_cache(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(CATALOG_PICKLE_PATH, "wb") as f:
            pickle.dump(self.assessments, f)

    def _build_indexes(self) -> None:
        for a in self.assessments:
            self._by_name[a.name.lower()] = a
            self._by_id[a.entity_id] = a
            self._by_url[a.link] = a

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def get_by_name(self, name: str) -> Optional[Assessment]:
        return self._by_name.get(name.lower())

    def search_by_name(self, query: str) -> List[Assessment]:
        """Fuzzy name search — returns assessments whose name contains the query."""
        q = query.lower()
        return [a for a in self.assessments if q in a.name.lower()]

    def get_by_id(self, entity_id: str) -> Optional[Assessment]:
        return self._by_id.get(entity_id)

    def url_exists(self, url: str) -> bool:
        return url in self._by_url

    def validate_recommendations(self, recs: List[dict]) -> List[dict]:
        """Filter out any recommendations whose URL is not in the catalog."""
        return [r for r in recs if r.get("url") in self._by_url]

    def filter_by_keys(self, key_codes: List[str]) -> List[Assessment]:
        """Return assessments matching any of the given key codes (K, P, A, ...)."""
        full_keys = {CODE_TO_KEYS.get(c, c) for c in key_codes}
        return [
            a for a in self.assessments
            if any(k in full_keys for k in a.keys)
        ]

    def filter_by_job_level(self, level: str) -> List[Assessment]:
        """Return assessments matching a job level (case-insensitive)."""
        level_lower = level.lower()
        return [
            a for a in self.assessments
            if any(level_lower in jl.lower() for jl in a.job_levels)
        ]

    def get_all_search_texts(self) -> List[str]:
        """Return search texts for all assessments (for BM25 / embedding)."""
        return [a.search_text for a in self.assessments]

    def get_all_names(self) -> List[str]:
        """Return all assessment names."""
        return [a.name for a in self.assessments]
