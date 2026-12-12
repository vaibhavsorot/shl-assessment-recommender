"""FastAPI entry point: GET /health and POST /chat."""
from __future__ import annotations

import logging
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .agent import Agent
from .catalog import load_catalog
from .retrieval import Retriever
from .schemas import ChatRequest, ChatResponse, Health

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

app = FastAPI(title="SHL Assessment Recommender", version="1.0.0")

# Built once at import so /health is only "ok" when the catalog and index are ready.
CATALOG = load_catalog()
RETRIEVER = Retriever(CATALOG)
AGENT = Agent(CATALOG, RETRIEVER)
log.info("catalog=%d items, embeddings=%s", len(CATALOG), RETRIEVER.has_embeddings)

FALLBACK_REPLY = ("Sorry, something went wrong on my side. Could you restate the role you're hiring for "
                  "and what you'd like to assess?")


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health()


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # Sync handler: FastAPI runs it in a worker thread, so concurrent calls don't block each other.
    try:
        return AGENT.respond(req.messages)
    except Exception:  # never let an internal error break the response schema
        log.exception("unhandled error in /chat")
        return ChatResponse(reply=FALLBACK_REPLY)


@app.exception_handler(RequestValidationError)
async def bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Malformed input still gets a schema-valid body (with 422 so clients can tell).
    log.warning("invalid request: %s", exc.errors()[:3])
    body = ChatResponse(reply="I couldn't read that request. Please send {\"messages\": [{\"role\": \"user\", "
                              "\"content\": \"...\"}]}.")
    return JSONResponse(status_code=422, content=body.model_dump())
