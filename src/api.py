"""
api.py — FastAPI backend for the MedQA RAG System.

Stage 1 of the Streamlit → web migration
(see ProjectGuide/WEB_PORT_MIGRATION_PLAN.md).

This wraps the existing HealthcareQAChain without altering any retrieval,
gating, or generation logic. Conversation history is supplied by the CLIENT
on every request, so the server holds no per-user state: one chain instance
serves all callers safely, there is nothing to evict, and it scales to
multiple worker processes unchanged.

Run (from the src/ directory):
    python -m uvicorn api:app --reload --port 8000

Then open http://127.0.0.1:8000/docs for the interactive Swagger UI.
"""

import csv
import json
import logging
import os
import re
import sys
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

from langchain_core.messages import HumanMessage, AIMessage

# chain.py / ingestion.py / config.py import each other by bare module name,
# so src/ must be importable even when uvicorn is started from elsewhere.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chain import HealthcareQAChain  # noqa: E402
from ratelimit import (  # noqa: E402
    RateLimiter,
    RateLimitExceeded,
    client_key,
)

# Groq signals its own quota with this; it reaches us through LangChain
# unchanged. Caught so the caller gets a readable 503 instead of a bare 500.
try:
    from openai import RateLimitError as UpstreamRateLimit  # noqa: E402
except ImportError:            # openai missing: nothing to special-case
    class UpstreamRateLimit(Exception):
        pass

# Longest conversation accepted from a client. History arrives in the request
# body, so without a cap a caller could grow the prompt — and the Groq token
# bill — without limit. 20 messages = 10 turns.
MAX_HISTORY_MESSAGES = 20

# Guards the two endpoints that spend Groq quota. See ratelimit.py for why
# there are two limits rather than one.
limiter = RateLimiter()

UPSTREAM_BUSY = (
    "The language model is rate limited right now. This demo runs on a free "
    "Groq allowance of 100 requests a day, shared by everyone. Please try again later."
)


def enforce_limit(request: Request) -> None:
    """Refuse with 429 + Retry-After, or return and let the request run."""
    try:
        limiter.check(client_key(request))
    except RateLimitExceeded as exc:
        log.warning("Rate limited (%s): %s", exc.scope, client_key(request))
        raise HTTPException(
            status_code=429,
            detail=exc.detail,
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc


# The Stage 2 frontend. It is served from this same origin as the API, which
# is exactly why no CORS configuration is required.
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# RAGAS evaluation output written by eval.py.
EVAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eval_results")

# A run is identified by its timestamp, and that value reaches the filesystem.
# It is therefore MATCHED strictly rather than sanitised: anything that is not
# exactly YYYYMMDD_HHMMSS is rejected before a path is ever built, so "../.."
# and friends cannot get through.
TIMESTAMP_RE = re.compile(r"^\d{8}_\d{6}$")

# How to tell that a stored answer is a refusal rather than an answer.
#
# The CSV's own `rag_fallback` column CANNOT be trusted for this. eval.py
# records chain.ask()'s `fallback` flag, which is set only when the similarity
# gate stops a question BEFORE generation. When retrieval clears the gate but
# the model then judges the retrieved context insufficient, it emits the
# refusal text itself and the flag stays False. In the 50-question run that is
# 2 flagged versus 19 actual refusals — so trusting the flag understates the
# refusal rate by nine times.
#
# Matching on a stable prefix rather than the full constant is deliberate:
# FALLBACK_RESPONSE has been reworded since these runs were scored ("to answer
# this." became "to answer this question."), so an equality test would match
# nothing at all on the stored files.
REFUSAL_MARKERS = (
    "i do not have enough verified information",
    "this question is beyond my current scope",
)


def is_refusal(answer: str) -> bool:
    """True when this stored answer is a refusal, however it was produced."""
    low = answer.strip().lower()
    return any(marker in low for marker in REFUSAL_MARKERS)

# Module-level singleton, populated by lifespan() at startup.
qa_chain: HealthcareQAChain | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the FAISS index (84 MB) and the MiniLM embedding model exactly once,
    at startup, instead of per request. Takes ~20-40s on a cold start.
    """
    global qa_chain
    qa_chain = HealthcareQAChain()
    yield
    qa_chain = None


app = FastAPI(
    title="MedQA RAG API",
    description=(
        "Evidence-grounded medical Q&A over the NIH MedQuAD corpus. "
        "Answers are strictly bounded by retrieved context; when retrieval "
        "confidence is too low the API refuses rather than guesses."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# NOTE: no CORS middleware on purpose. Stage 2 serves the frontend from this
# same origin via StaticFiles, so there is no cross-origin request to allow.
# Add CORSMiddleware only if the frontend is later split onto its own host.


# ─────────────────────────────────────────────
# WIRE MODELS
# ─────────────────────────────────────────────
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Message] = Field(
        default_factory=list,
        description="Conversation so far. Pass the previous response's "
                    "`history` back to continue; omit to start fresh.",
    )


class Source(BaseModel):
    original_question: str
    qtype: str
    source: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    fallback: bool
    fallback_type: str | None
    history: list[Message]
    timings: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    chunk_count: int | None
    # How much of today's shared question budget is gone. Exposed so the
    # demo can be monitored without reading container logs.
    usage: dict | None = None


class EvalRunSummary(BaseModel):
    timestamp: str
    eval_size: int
    metric: str
    rag_faithfulness: float | None
    baseline_faithfulness: float | None
    faithfulness_delta: float | None
    has_rows: bool


class EvalRow(BaseModel):
    question: str
    qtype: str
    ground_truth: str
    rag_answer: str
    baseline_answer: str
    rag_fallback: bool   # the stored flag: gate refusals only
    refused: bool        # derived from the answer text: every refusal


class EvalRunDetail(BaseModel):
    timestamp: str
    eval_size: int
    metric: str
    # Scores are "N/A" strings where a metric was skipped in that run, so
    # these stay loosely typed rather than forcing a float.
    rag_scores: dict[str, float | str]
    baseline_scores: dict[str, float | str]
    faithfulness_delta: float | None
    refusal_rate: float | None       # every refusal, from the answer text
    gate_refusals: int               # subset stopped before generation
    model_refusals: int              # subset the model declined on retrieved context
    rows: list[EvalRow]


# ─────────────────────────────────────────────
# LANGCHAIN <-> JSON CONVERSION
# HumanMessage / AIMessage are not JSON-serializable, so the API boundary
# translates in both directions.
# ─────────────────────────────────────────────
def from_wire(messages: list[Message]) -> list:
    return [
        HumanMessage(content=m.content) if m.role == "user"
        else AIMessage(content=m.content)
        for m in messages
    ]


def to_wire(messages: list) -> list[Message]:
    return [
        Message(
            role="user" if isinstance(m, HumanMessage) else "assistant",
            content=m.content,
        )
        for m in messages
    ]


def history_to_json(messages: list) -> list[dict]:
    """Plain dicts, for hand-serialising into an SSE frame."""
    return [m.model_dump() for m in to_wire(messages)]


def sse(event: str, data: dict) -> str:
    """One Server-Sent Events frame. The blank line terminates it."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────
@app.post("/api/ask", response_model=AskResponse)
async def ask(req: AskRequest, request: Request) -> AskResponse:
    """
    Answer one question against retrieved NIH MedQuAD context.

    Returns the answer, its source citations, whether the zero-guessing
    policy refused to answer, the updated conversation history, and a
    per-stage latency breakdown.
    """
    if qa_chain is None:
        raise HTTPException(status_code=503, detail="Chain is still loading")

    enforce_limit(request)

    history = from_wire(req.history[-MAX_HISTORY_MESSAGES:])

    # chain.ask() is synchronous and makes blocking HTTP calls to Groq, so it
    # must not run on the event loop — that would stall every other request.
    try:
        result = await run_in_threadpool(qa_chain.ask, req.question, history)
    except UpstreamRateLimit as exc:
        log.warning("Groq rate limit reached: %s", exc)
        raise HTTPException(status_code=503, detail=UPSTREAM_BUSY,
                            headers={"Retry-After": "900"}) from exc

    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
        fallback=result["fallback"],
        fallback_type=result["fallback_type"],
        history=to_wire(result["history"]),
        timings=result["timings"],
    )


@app.post("/api/ask/stream")
async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
    """
    Same as `/api/ask`, but streams the answer token-by-token over
    Server-Sent Events. Total latency is unchanged — what improves is
    *perceived* latency, since text starts rendering immediately instead
    of after the whole answer is generated.

    Frame sequence:

        event: sources   data: {"sources": [...]}      (before any token)
        event: token     data: {"text": "..."}         (many)
        event: done      data: {"answer", "history", "timings", ...}

    A refusal sends a single `refusal` frame and no tokens. A mid-stream
    failure sends an `error` frame — the HTTP status is already 200 by
    then, so errors cannot be reported any other way.
    """
    if qa_chain is None:
        raise HTTPException(status_code=503, detail="Chain is still loading")

    # Before the response starts: once streaming begins the status is 200
    # and a 429 can no longer be expressed.
    enforce_limit(request)

    history = from_wire(req.history[-MAX_HISTORY_MESSAGES:])

    async def events():
        try:
            async for event in qa_chain.astream_ask(req.question, history):
                kind = event.pop("type")
                if "history" in event:
                    event["history"] = history_to_json(event["history"])
                yield sse(kind, event)
        except UpstreamRateLimit as exc:
            log.warning("Groq rate limit reached mid-stream: %s", exc)
            yield sse("error", {"detail": UPSTREAM_BUSY})
        except Exception as exc:                      # noqa: BLE001
            log.exception("Streaming failed")
            yield sse("error", {"detail": str(exc)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Stops nginx and friends from buffering the stream, which would
            # defeat the entire point by delivering it all at the end.
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Readiness probe. Also reports how many chunks the loaded index holds."""
    if qa_chain is None:
        return HealthResponse(
            status="loading", index_loaded=False, chunk_count=None,
            usage=limiter.snapshot(),
        )

    faiss_index = getattr(qa_chain.vectorstore, "index", None)
    return HealthResponse(
        status="ok",
        index_loaded=True,
        chunk_count=getattr(faiss_index, "ntotal", None),
        usage=limiter.snapshot(),
    )


# ─────────────────────────────────────────────
# EVALUATION RESULTS
# ─────────────────────────────────────────────
def as_float(value) -> float | None:
    """Scores are the string 'N/A' when a metric was skipped in that run."""
    return value if isinstance(value, (int, float)) else None


def run_file(timestamp: str, prefix: str, ext: str) -> str:
    """Resolve a run's file, rejecting anything that is not a real run id."""
    if not TIMESTAMP_RE.match(timestamp):
        raise HTTPException(status_code=400, detail="Malformed run id")
    path = os.path.join(EVAL_DIR, f"{prefix}{timestamp}.{ext}")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    return path


@app.get("/api/eval-runs", response_model=list[EvalRunSummary])
async def eval_runs() -> list[EvalRunSummary]:
    """Every RAGAS run found in data/eval_results, newest first."""
    if not os.path.isdir(EVAL_DIR):
        return []

    summaries: list[EvalRunSummary] = []
    for name in sorted(os.listdir(EVAL_DIR), reverse=True):
        if not (name.startswith("scores_") and name.endswith(".json")):
            continue
        with open(os.path.join(EVAL_DIR, name), encoding="utf-8") as fh:
            data = json.load(fh)
        stamp = data.get("timestamp") or name[len("scores_"):-len(".json")]
        summaries.append(EvalRunSummary(
            timestamp=stamp,
            eval_size=data.get("eval_size", 0),
            metric=data.get("metric", "unknown"),
            rag_faithfulness=as_float(data.get("rag_scores", {}).get("faithfulness")),
            baseline_faithfulness=as_float(data.get("baseline_scores", {}).get("faithfulness")),
            faithfulness_delta=as_float(data.get("faithfulness_delta")),
            has_rows=os.path.isfile(os.path.join(EVAL_DIR, f"eval_results_{stamp}.csv")),
        ))
    return summaries


@app.get("/api/eval-runs/{timestamp}", response_model=EvalRunDetail)
async def eval_run(timestamp: str) -> EvalRunDetail:
    """
    One run: its headline scores plus the per-question rows behind them.

    Also reports `refusal_rate` — the share of benchmark questions that came
    back refused. That is not in the stored scores, but it is the number that
    explains them: a refusal contributes nothing useful to faithfulness, so a
    high refusal rate drags the headline figure down.

    It is split into `gate_refusals` (stopped by the similarity threshold) and
    `model_refusals` (retrieval cleared the gate, the model declined anyway),
    because only the first is what the stored `rag_fallback` column counts.
    """
    with open(run_file(timestamp, "scores_", "json"), encoding="utf-8") as fh:
        data = json.load(fh)

    rows: list[EvalRow] = []
    csv_path = os.path.join(EVAL_DIR, f"eval_results_{timestamp}.csv")
    if os.path.isfile(csv_path):
        # Answers contain embedded newlines, so this needs a real CSV reader —
        # splitting on "\n" would shred the file into nonsense.
        with open(csv_path, encoding="utf-8", newline="") as fh:
            for raw in csv.DictReader(fh):
                answer = raw.get("rag_answer", "")
                rows.append(EvalRow(
                    question=raw.get("question", ""),
                    qtype=raw.get("qtype", ""),
                    ground_truth=raw.get("ground_truth", ""),
                    rag_answer=answer,
                    baseline_answer=raw.get("baseline_answer", ""),
                    rag_fallback=str(raw.get("rag_fallback", "")).strip().lower()
                    in ("true", "1", "yes"),
                    refused=is_refusal(answer),
                ))

    refused = sum(1 for row in rows if row.refused)
    gated = sum(1 for row in rows if row.rag_fallback)
    return EvalRunDetail(
        timestamp=data.get("timestamp", timestamp),
        eval_size=data.get("eval_size", len(rows)),
        metric=data.get("metric", "unknown"),
        rag_scores=data.get("rag_scores", {}),
        baseline_scores=data.get("baseline_scores", {}),
        faithfulness_delta=as_float(data.get("faithfulness_delta")),
        refusal_rate=(refused / len(rows)) if rows else None,
        gate_refusals=gated,
        model_refusals=refused - gated,
        rows=rows,
    )


@app.get("/api/eval-runs/{timestamp}/csv", include_in_schema=False)
async def eval_run_csv(timestamp: str) -> FileResponse:
    """The raw per-question CSV for one run, as a download."""
    return FileResponse(
        run_file(timestamp, "eval_results_", "csv"),
        media_type="text/csv",
        filename=f"eval_results_{timestamp}.csv",
    )


# ─────────────────────────────────────────────
# FRONTEND
# Mounted last so the /api/* routes above always win. StaticFiles is
# mounted at /static rather than at "/", which would shadow everything.
# ─────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page frontend."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
