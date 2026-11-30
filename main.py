"""
Om Agent Backend — FastAPI application entry point.

Routes:
    GET  /health        — liveness check
    POST /agent/run     — stream the multi-agent pipeline via SSE
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from agents.base import get_http_client
from agents.orchestrator_pipeline import run_pipeline, run_refine_pipeline
from agents.streaming import stream_with_cancellation
from agents.workspace_chat import run_workspace_chat
from models.schemas import AgentChatRequest, AgentRefineRequest, AgentRunRequest, HealthResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up the shared HTTP client on startup; close it on shutdown."""
    logger.info("Om Agent backend starting up…")
    get_http_client()  # ensure client is created
    yield
    client = get_http_client()
    if not client.is_closed:
        await client.aclose()
    logger.info("Om Agent backend shut down cleanly.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Om Agent Backend",
    description=(
        "Multi-agent AI orchestration system. "
        "Streams progress from 5 specialist agents via SSE."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins so that a GitHub Pages frontend can reach this backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# SSE plumbing
# ---------------------------------------------------------------------------

# Headers that disable proxy/Nginx buffering so events reach the browser live.
_SSE_HEADERS = {
    "X-Accel-Buffering": "no",
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
}


def _sse_response(
    pipeline: AsyncGenerator[dict, None],
    request: Request,
    *,
    stream_name: str,
) -> StreamingResponse:
    """Wrap a pipeline generator as a cancellation-aware SSE response.

    Every event is JSON-serialized onto a ``data:`` line. The stream stops early
    if the client disconnects (``request.is_disconnected``), and any unhandled
    pipeline error is surfaced as a terminal ``error`` + ``done`` pair rather
    than a broken connection. Internal-only keys (``_full_text``) are stripped.
    """

    async def event_stream():
        guarded = stream_with_cancellation(pipeline, request.is_disconnected)
        try:
            async for event in guarded:
                event.pop("_full_text", None)
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unhandled error in %s stream", stream_name)
            yield (
                "data: "
                + json.dumps({
                    "type": "error",
                    "agent": "Pipeline",
                    "message": f"Internal server error: {exc}",
                })
                + "\n\n"
            )
            yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", tags=["Meta"])
async def root() -> dict:
    """Landing route so the Space preview shows status instead of a 404."""
    return {
        "service": "Om Agent Backend",
        "status": "ok",
        "version": "1.0.0",
        "endpoints": ["/health", "/agent/run", "/agent/refine", "/agent/chat"],
    }


@app.get("/health", response_model=HealthResponse, tags=["Meta"])
async def health() -> HealthResponse:
    """Liveness probe."""
    return HealthResponse()


@app.post("/agent/run", tags=["Agent"])
async def agent_run(body: AgentRunRequest, request: Request) -> StreamingResponse:
    """
    Run the full Om Agent pipeline and stream progress as Server-Sent Events.

    The client should open this as an EventSource (or read the body as a stream).
    Each event is a JSON object on a `data:` line followed by a blank line.
    Disconnecting the request cancels the pipeline.
    """
    if not body.api_key or body.api_key.strip() == "":
        raise HTTPException(
            status_code=400,
            detail="api_key is required. Please provide your Gemini or Groq API key.",
        )

    pipeline = run_pipeline(
        user_prompt=body.prompt,
        api_key=body.api_key.strip(),
        provider=body.provider,
        mode=body.mode,
    )
    return _sse_response(pipeline, request, stream_name="run")


@app.post("/agent/refine", tags=["Agent"])
async def agent_refine(body: AgentRefineRequest, request: Request) -> StreamingResponse:
    """
    Refine an existing project. Takes current files + a refinement instruction,
    runs only Coder + Reviewer to apply the changes. Disconnecting cancels it.
    """
    if not body.api_key or body.api_key.strip() == "":
        raise HTTPException(status_code=400, detail="api_key is required.")

    pipeline = run_refine_pipeline(
        refinement_prompt=body.prompt,
        current_files=body.files,
        conversation=body.conversation,
        api_key=body.api_key.strip(),
        provider=body.provider,
    )
    return _sse_response(pipeline, request, stream_name="refine")


@app.post("/agent/chat", tags=["Agent"])
async def agent_chat(body: AgentChatRequest, request: Request) -> StreamingResponse:
    """
    Unified workspace conversation endpoint.
    Agent decides what to do based on message + context:
    - Fresh build (no files, user describes what to build)
    - Add feature (files exist, user wants something new)
    - Fix bug (files exist, user reports issue)
    - Answer question (no code change needed)

    Disconnecting the request cancels any in-flight generation.
    """
    if not body.api_key or body.api_key.strip() == "":
        raise HTTPException(status_code=400, detail="api_key is required.")

    pipeline = run_workspace_chat(
        message=body.message,
        files=body.files,
        history=body.history,
        api_key=body.api_key.strip(),
        provider=body.provider,
        discuss=body.discuss,
    )
    return _sse_response(pipeline, request, stream_name="chat")


# ---------------------------------------------------------------------------
# Dev entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Local dev only: bind to loopback. Hosted deploys (Dockerfile, Procfile,
    # railway.toml, render.yaml) start uvicorn themselves behind the platform's
    # proxy. To reach a dev server from another machine, use an SSH tunnel
    # (ssh -L 8000:127.0.0.1:8000 <host>) instead of widening this bind.
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info",
    )
