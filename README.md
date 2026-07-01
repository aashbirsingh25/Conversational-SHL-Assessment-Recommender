# SHL Assessment Recommender

A conversational agent that helps hiring managers find the right SHL assessments through multi-turn dialogue.

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up environment
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 3. Pre-build indexes (optional, speeds up first start)
```bash
python -m scripts.build_index
```

### 4. Run the server
```bash
uvicorn app.main:app --reload --port 8000
```

### 5. Test
```bash
# Health check
curl http://localhost:8000/health

# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "I need to hire a Java developer"}]}'
```

## Architecture

```
Conversation → Rule-based State Extraction → Action Router
                                                  │
                          ┌───────┬───────┬───────┼───────┐
                       CLARIFY RECOMMEND REFINE COMPARE REFUSE
                          │       │       │       │       │
                          │    Hybrid     │    Catalog    │
                          │   Retrieval   │    Lookup     │
                          │  (BM25+FAISS) │              │
                          │       │       │       │       │
                          └───────┴───Gemini──────┴───────┘
                                      │
                              Validated Response
```

The service stores no session state. Every `/chat` request reconstructs the `ConversationState` solely from the supplied message history.

Comparisons bypass semantic search entirely and rely on exact catalog lookups to prevent hallucination.

## API

- `GET /health` → `{"status": "ok"}`
- `POST /chat` → `{"reply": "...", "recommendations": [...], "end_of_conversation": false}`

## Tech Stack

- **FastAPI** — API framework
- **Gemini 2.0 Flash** — LLM for response generation
- **FAISS** — Semantic vector search
- **rank-bm25** — Keyword search
- **sentence-transformers** — Embedding generation (all-MiniLM-L6-v2)
