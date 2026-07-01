"""Core agent: action router + Gemini integration.

Pipeline per request:
    messages ──► extract_state() ──► action router ──►
        CLARIFY  → LLM with clarify prompt
        RECOMMEND → retrieve → rerank → LLM selects from candidates
        REFINE   → retrieve → rerank → LLM updates selection
        COMPARE  → catalog lookup → LLM compares
        REFUSE   → LLM polite refusal
    ──► validate response ──► ChatResponse
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

import google.generativeai as genai

from app.catalog import CatalogStore
from app.config import GEMINI_API_KEY, MAX_RECOMMENDATIONS, MODEL_NAME
from app.models import ChatRequest, ChatResponse, ConversationState, Recommendation
from app.prompts import (
    CANDIDATE_CONTEXT_TEMPLATE,
    CLARIFY_INSTRUCTION,
    COMPARE_INSTRUCTION,
    RECOMMEND_INSTRUCTION,
    REFINE_INSTRUCTION,
    REFUSE_INSTRUCTION,
    SYSTEM_PROMPT,
    format_candidates,
    format_known_context,
)
from app.retrieval import HybridRetriever
from app.state import build_search_query, extract_state

logger = logging.getLogger(__name__)


class SHLAgent:
    """Stateless SHL Assessment Recommender agent."""

    def __init__(self) -> None:
        genai.configure(api_key=GEMINI_API_KEY)
        self.model = genai.GenerativeModel(MODEL_NAME)
        self.catalog = CatalogStore.get_instance()
        self.retriever = HybridRetriever.get_instance()

    async def handle_chat(self, request: ChatRequest) -> ChatResponse:
        """Process a chat request and return a response."""
        try:
            # Step 1: Extract structured state from conversation
            state = extract_state(request.messages)
            logger.info(f"Action={state.action} | Role={state.role} | "
                        f"Skills={state.skills} | Seniority={state.seniority} | "
                        f"Turn={state.turn_count}")

            # Step 2: Route to appropriate handler
            if state.action == "REFUSE":
                return await self._handle_refuse(request, state)
            elif state.action == "COMPARE":
                return await self._handle_compare(request, state)
            elif state.action == "CLARIFY":
                return await self._handle_clarify(request, state)
            elif state.action == "REFINE":
                return await self._handle_recommend(request, state, is_refine=True)
            else:  # RECOMMEND
                return await self._handle_recommend(request, state, is_refine=False)

        except Exception as e:
            logger.error(f"Agent error: {e}", exc_info=True)
            return ChatResponse(
                reply="I apologize, but I encountered an issue processing your request. "
                      "Could you please rephrase what kind of SHL assessment you're looking for?",
                recommendations=[],
                end_of_conversation=False,
            )

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    async def _handle_clarify(
        self, request: ChatRequest, state: ConversationState
    ) -> ChatResponse:
        """Ask clarifying questions — no recommendations yet."""
        known = format_known_context(state)
        instruction = CLARIFY_INSTRUCTION.format(known_context=known)

        prompt = self._build_prompt(request, state, instruction, candidates_text="")
        raw = await self._call_llm(prompt)
        response = self._parse_response(raw)

        # Force empty recommendations for clarify
        response.recommendations = []
        return response

    async def _handle_recommend(
        self, request: ChatRequest, state: ConversationState, is_refine: bool = False
    ) -> ChatResponse:
        """Retrieve candidates, let LLM select, validate output."""
        # Build search query from state
        query = build_search_query(state)
        if not query:
            # Fallback: use the last user message
            for msg in reversed(request.messages):
                if msg.role == "user":
                    query = msg.content
                    break

        # Retrieve candidates
        candidates = self.retriever.search(query, state)
        if not candidates:
            return ChatResponse(
                reply="I couldn't find assessments matching your requirements. "
                      "Could you provide more details about the role or skills needed?",
                recommendations=[],
                end_of_conversation=False,
            )

        # Format candidates for the LLM
        candidates_text = format_candidates(candidates)
        known = format_known_context(state)

        if is_refine:
            instruction = REFINE_INSTRUCTION.format(known_context=known)
        else:
            instruction = RECOMMEND_INSTRUCTION.format(known_context=known)

        prompt = self._build_prompt(request, state, instruction, candidates_text)
        raw = await self._call_llm(prompt)
        response = self._parse_response(raw)

        # Validate: all recommendations must be from catalog
        if response.recommendations:
            validated = []
            for rec in response.recommendations:
                if self.catalog.url_exists(rec.url):
                    validated.append(rec)
                else:
                    # Try to fix by looking up the name
                    assessment = self.catalog.get_by_name(rec.name)
                    if assessment:
                        validated.append(Recommendation(
                            name=assessment.name,
                            url=assessment.link,
                            test_type=assessment.test_type,
                        ))
            response.recommendations = validated[:MAX_RECOMMENDATIONS]

        # If LLM returned no valid recommendations, build from retrieval
        if not response.recommendations and candidates:
            response.recommendations = [
                Recommendation(
                    name=c.name,
                    url=c.link,
                    test_type=c.test_type,
                )
                for c in candidates[:5]
            ]

        return response

    async def _handle_compare(
        self, request: ChatRequest, state: ConversationState
    ) -> ChatResponse:
        """Compare specific assessments — bypasses search."""
        # Look up assessments by name
        compare_assessments = []
        for name in state.comparison_assessments:
            assessment = self.catalog.get_by_name(name)
            if assessment:
                compare_assessments.append(assessment)

        # If we couldn't find by exact name, try fuzzy search
        if len(compare_assessments) < 2:
            last_msg = request.messages[-1].content if request.messages else ""
            fuzzy_results = []
            for word in re.split(r'\s+and\s+|\s+vs\.?\s+|\s*,\s*', last_msg):
                word = word.strip()
                if len(word) > 2:
                    results = self.catalog.search_by_name(word)
                    fuzzy_results.extend(results[:1])
            compare_assessments = list({a.entity_id: a for a in
                                         compare_assessments + fuzzy_results}.values())

        if len(compare_assessments) < 2:
            return ChatResponse(
                reply="I couldn't find the assessments you'd like to compare. "
                      "Could you provide their exact names from the SHL catalog?",
                recommendations=[],
                end_of_conversation=False,
            )

        candidates_text = format_candidates(compare_assessments)
        instruction = COMPARE_INSTRUCTION

        prompt = self._build_prompt(request, state, instruction, candidates_text)
        raw = await self._call_llm(prompt)
        response = self._parse_response(raw)

        # Comparisons should have empty recommendations
        response.recommendations = []
        return response

    async def _handle_refuse(
        self, request: ChatRequest, state: ConversationState
    ) -> ChatResponse:
        """Politely refuse off-topic requests."""
        prompt = self._build_prompt(
            request, state, REFUSE_INSTRUCTION, candidates_text=""
        )
        raw = await self._call_llm(prompt)
        response = self._parse_response(raw)
        response.recommendations = []
        return response

    # ------------------------------------------------------------------
    # LLM interaction
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        request: ChatRequest,
        state: ConversationState,
        instruction: str,
        candidates_text: str,
    ) -> str:
        """Build the full prompt for the LLM."""
        parts = [SYSTEM_PROMPT]

        if candidates_text:
            parts.append(CANDIDATE_CONTEXT_TEMPLATE.format(candidates=candidates_text))

        parts.append(instruction)

        # Add conversation history
        parts.append("\n═══════════════════════════════════════════════════════════════")
        parts.append("CONVERSATION HISTORY")
        parts.append("═══════════════════════════════════════════════════════════════\n")
        for msg in request.messages:
            role_label = "USER" if msg.role == "user" else "ASSISTANT"
            parts.append(f"{role_label}: {msg.content}")

        parts.append("\n\nRespond with the JSON object now:")
        return "\n\n".join(parts)

    async def _call_llm(self, prompt: str) -> str:
        """Call Gemini and return the raw text response."""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=1024,
                ),
            )
            return response.text
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return json.dumps({
                "reply": "I'm temporarily unable to generate recommendations. Please try again.",
                "recommendations": [],
                "end_of_conversation": False,
            })

    def _parse_response(self, raw: str) -> ChatResponse:
        """Parse the LLM's JSON response into a ChatResponse."""
        # Strip markdown code fences if present
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Try to extract JSON from the response
            json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    logger.error(f"Failed to parse LLM response: {raw[:200]}")
                    return ChatResponse(
                        reply="I'd like to help you find the right SHL assessment. "
                              "Could you tell me more about the role you're hiring for?",
                        recommendations=[],
                        end_of_conversation=False,
                    )
            else:
                logger.error(f"No JSON found in LLM response: {raw[:200]}")
                return ChatResponse(
                    reply=cleaned[:500] if cleaned else
                          "Could you tell me more about the role you're hiring for?",
                    recommendations=[],
                    end_of_conversation=False,
                )

        # Build ChatResponse
        recs = []
        for r in data.get("recommendations", []):
            if isinstance(r, dict) and "name" in r and "url" in r:
                recs.append(Recommendation(
                    name=r["name"],
                    url=r["url"],
                    test_type=r.get("test_type", "K"),
                ))

        return ChatResponse(
            reply=data.get("reply", ""),
            recommendations=recs,
            end_of_conversation=data.get("end_of_conversation", False),
        )
