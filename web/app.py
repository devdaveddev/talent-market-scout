"""Minimal web UI backend.

    uv run uvicorn web.app:app --reload        → http://127.0.0.1:8000

POST /api/runs                 start a run, streams NDJSON events
POST /api/runs/{id}/resume     answer a pause, streams NDJSON events
GET  /api/prefs/{user_id}      long-term preferences stored for a user
GET  /api/graph                Mermaid source of the graph
GET  /healthz                  liveness + uptime (used by Render and the keep-alive ticker)
GET  /api/access               whether runs need an access code

Access code: when ACCESS_CODE is set, starting or resuming a run needs the header
X-Access-Code with that value. Runs spend OpenAI and Adzuna credit, so a public
deploy should set it. Everything else (page, health check, graph) stays open.

Keep-alive: Render's free tier stops a web service after ~15 minutes without
inbound traffic. When KEEP_ALIVE_URL (or Render's RENDER_EXTERNAL_URL) is set,
a background task requests {url}/healthz every KEEP_ALIVE_INTERVAL seconds
(default 600), which counts as inbound traffic. The page also pings /healthz
every 30 s while it is open and shows the result in the header ticker.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from scout.config import RunContext
from scout.memory import load_prefs
from scout.runner import ScoutRunner

logging.basicConfig(level=logging.INFO)
# httpx logs full request URLs, and Adzuna takes its key as a query parameter
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("web")
STARTED = time.time()
KEEP_ALIVE_URL = (os.getenv("KEEP_ALIVE_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").rstrip("/")
KEEP_ALIVE_INTERVAL = int(os.getenv("KEEP_ALIVE_INTERVAL", "600"))
keep_alive_state: dict[str, Any] = {"enabled": bool(KEEP_ALIVE_URL), "last_ping": None, "last_status": None}
ACCESS_CODE = os.getenv("ACCESS_CODE", "").strip()


def _check_access(code: str | None) -> None:
    """Gate the endpoints that spend API credit. compare_digest avoids leaking the code through timing."""
    if ACCESS_CODE and not hmac.compare_digest((code or "").strip().encode(), ACCESS_CODE.encode()):
        raise HTTPException(status_code=401, detail="Access code missing or wrong")


async def _keep_alive() -> None:
    async with httpx.AsyncClient(timeout=15) as client:
        while True:
            await asyncio.sleep(KEEP_ALIVE_INTERVAL)
            try:
                r = await client.get(f"{KEEP_ALIVE_URL}/healthz", params={"source": "keep-alive"})
                keep_alive_state["last_status"] = r.status_code
            except httpx.HTTPError as e:
                keep_alive_state["last_status"] = f"error: {type(e).__name__}"
                log.warning("keep-alive ping failed: %s", e)
            keep_alive_state["last_ping"] = datetime.now(timezone.utc).isoformat(timespec="seconds")


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(_keep_alive()) if KEEP_ALIVE_URL else None
    if task:
        log.info("keep-alive: pinging %s/healthz every %ss", KEEP_ALIVE_URL, KEEP_ALIVE_INTERVAL)
    yield
    if task:
        task.cancel()


app = FastAPI(title="Talent Market Scout", lifespan=lifespan)
runner = ScoutRunner()
STATIC = Path(__file__).parent / "static"


class StartRequest(BaseModel):
    request: str = Field(min_length=2, max_length=300)
    user_id: str = "default"
    review_plan: bool = False


class ResumeRequest(BaseModel):
    value: Any


def _ndjson(events: Iterator[dict]) -> StreamingResponse:
    def gen():
        try:
            for ev in events:
                yield json.dumps(ev, default=str) + "\n"
        except Exception as e:  # surface failures to the page instead of a dropped connection
            logging.exception("run failed")
            yield json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/api/access")
def access():
    return {"required": bool(ACCESS_CODE)}


@app.post("/api/runs")
def start_run(body: StartRequest, x_access_code: str | None = Header(default=None)):
    _check_access(x_access_code)
    thread_id, events = runner.start(body.request.strip(), body.user_id.strip() or "default",
                                     RunContext(review_plan=body.review_plan))
    return _ndjson(_chain(thread_id, events))


def _chain(thread_id: str, events: Iterator[dict]) -> Iterator[dict]:
    yield {"type": "started", "thread_id": thread_id}
    yield from events


@app.post("/api/runs/{thread_id}/resume")
def resume_run(thread_id: str, body: ResumeRequest, x_access_code: str | None = Header(default=None)):
    _check_access(x_access_code)
    return _ndjson(runner.resume(thread_id, body.value))


@app.get("/api/prefs/{user_id}")
def prefs(user_id: str):
    return load_prefs(runner.store, user_id)


@app.get("/api/graph", response_class=PlainTextResponse)
def graph():
    return runner.graph.get_graph().draw_mermaid()


@app.get("/healthz")
def healthz():
    return {"status": "ok", "uptime_s": round(time.time() - STARTED),
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "keep_alive": {**keep_alive_state, "interval_s": KEEP_ALIVE_INTERVAL}}


@app.head("/healthz", include_in_schema=False)
def healthz_head():
    return None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})
