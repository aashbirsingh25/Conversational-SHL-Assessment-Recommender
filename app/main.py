"""FastAPI application — SHL Assessment Recommender.

Endpoints:
    GET  /health → {"status": "ok"}
    POST /chat   → ChatResponse
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agent import SHLAgent
from app.catalog import CatalogStore
from app.models import ChatRequest, ChatResponse
from app.retrieval import HybridRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize catalog, retriever, and agent on startup."""
    logger.info("Starting up — loading catalog and building indexes...")
    start = time.time()

    # Initialize singletons (order matters)
    CatalogStore.get_instance()
    HybridRetriever.get_instance()
    app.state.agent = SHLAgent()

    elapsed = time.time() - start
    catalog = CatalogStore.get_instance()
    logger.info(
        f"Ready in {elapsed:.1f}s — {len(catalog.assessments)} assessments loaded"
    )
    yield
    logger.info("Shutting down...")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for recommending SHL assessments",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def read_root():
    """Root endpoint for basic health checks (Render pings this by default)."""
    return {"status": "ok", "service": "SHL Assessment Recommender"}

@app.get("/health")
async def health():
    """Readiness check. Returns {"status": "ok"} with HTTP 200."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a stateless conversation and return the agent's response.

    The full conversation history is sent on every request.
    The service stores no per-conversation state.
    """
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages array is empty")

    agent: SHLAgent = app.state.agent
    start = time.time()

    response = await agent.handle_chat(request)

    elapsed = time.time() - start
    logger.info(
        f"Chat response in {elapsed:.1f}s | "
        f"recs={len(response.recommendations)} | "
        f"eoc={response.end_of_conversation}"
    )

    return response
