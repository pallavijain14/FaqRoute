"""
FastAPI controller for FaqRoute (faqroute.ai).
GET  /        — dark-blue UI showing orchestrator + routing function + RAG answer
GET  /health  — liveness
POST /ingest  — rebuild HR and Tech Chroma collections
POST /ask     — orchestrator classifies; routing function picks HR or Tech RAG
Java analogue: @RestController that calls a dispatcher service.
"""

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import APIError, AuthenticationError

from app.agents.orchestrator import handle_question
from app.config import settings
from app.schemas import AskRequest, AskResponse, ChunkRelated
from app.services.ingest import build_all_indexes
from app.services.metrics import append_metrics_csv, build_metrics

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="FaqRoute",
    description="Multi-agent support desk: orchestrator classifies, routing function dispatches to Chroma-backed HR/Tech RAG.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def homepage():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "service": "FaqRoute"}


@app.post("/ingest")
async def ingest():
    try:
        return build_all_indexes()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    started_at = time.perf_counter()

    try:
        result = await handle_question(request.question)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=503,
            detail="LLM authentication failed. Check OPENAI_API_KEY.",
        ) from exc
    except APIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc) or "Unexpected error while processing the question.",
        ) from exc

    metrics = build_metrics(started_at, result["usage"], settings.OPENAI_MODEL)
    append_metrics_csv(
        metrics,
        request.question,
        result["intent"],
        result["routed_agent"],
    )

    return AskResponse(
        user_question=request.question,
        intent=result["intent"],
        routed_agent=result["routed_agent"],
        system_answer=result["system_answer"],
        chunks_related=[ChunkRelated(**chunk) for chunk in result["chunks_related"]],
        metrics=metrics,
    )
