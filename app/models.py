"""Pydantic models for request/response schemas.

The schema is non-negotiable — deviating breaks the automated evaluator.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class Message(BaseModel):
    """A single message in the conversation history."""
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """POST /chat request body — full stateless conversation history."""
    messages: List[Message]


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------

class Recommendation(BaseModel):
    """A single recommended assessment."""
    name: str
    url: str
    test_type: str  # single-letter code: K, P, A, S, C, B, D, E


class ChatResponse(BaseModel):
    """POST /chat response body."""
    reply: str
    recommendations: List[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


# ---------------------------------------------------------------------------
# Internal: Conversation State
# ---------------------------------------------------------------------------

class ConversationState(BaseModel):
    """Structured state extracted from conversation history (rule-based)."""
    role: str = ""                      # e.g. "Java developer"
    skills: List[str] = Field(default_factory=list)     # e.g. ["Java", "SQL"]
    seniority: str = ""                 # e.g. "mid-level", "senior"
    assessment_types: List[str] = Field(default_factory=list)  # e.g. ["knowledge", "personality"]
    language: str = ""                  # e.g. "English"
    remote: str = ""                    # "yes" / "no" / ""
    constraints: List[str] = Field(default_factory=list)  # free-text constraints
    excluded_types: List[str] = Field(default_factory=list)  # types to exclude
    comparison_assessments: List[str] = Field(default_factory=list)  # names to compare
    action: str = "CLARIFY"             # CLARIFY | RECOMMEND | REFINE | COMPARE | REFUSE
    turn_count: int = 0
    has_enough_context: bool = False
