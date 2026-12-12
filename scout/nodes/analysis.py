"""Step 4: analyse postings. Fan out batches in parallel with Send, then merge deterministically."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import Send

from .. import prompts
from ..analytics import build_facts
from ..config import RunContext
from ..llm import structured
from ..schemas import BatchExtraction
from ..state import ScoutState

log = logging.getLogger(__name__)
SNIPPET_CHARS = 700


def _pool(state: ScoutState, ctx: RunContext) -> list[str]:
    """Relevant postings, newest first, capped at max_analyse to bound LLM cost."""
    postings = state.get("postings", {})
    ids = [pid for pid in state.get("relevant_ids", []) if pid in postings]
    ids.sort(key=lambda pid: postings[pid].get("created") or "", reverse=True)
    return ids[: ctx.max_analyse]


def prepare_analysis(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context or RunContext()
    ids = _pool(state, ctx)
    batches = (len(ids) + ctx.batch_size - 1) // ctx.batch_size
    update: dict[str, Any] = {"analysis_batches": batches, "extractions": []}
    total = len(state.get("relevant_ids", []))
    if total > len(ids):
        update["assumptions"] = [f"Analysed the {len(ids)} most recent of {total} relevant postings (cost cap)."]
    return update


def fan_out(state: ScoutState, runtime: Runtime[RunContext]) -> list[Send] | str:
    """Conditional edge returning one Send per batch: LangGraph runs them in parallel.

    Each Send carries its own small payload (not the whole state), so batches
    are independent and their results meet again in `merge` via the
    `extractions` reducer (operator.add).
    """
    ctx = runtime.context or RunContext()
    ids = _pool(state, ctx)
    if not ids:
        return "merge"
    postings = state["postings"]
    req = state["request"]
    sends = []
    for b, start in enumerate(range(0, len(ids), ctx.batch_size)):
        batch = [{"posting_id": pid, "title": postings[pid]["title"], "company": postings[pid]["company"],
                  "location": postings[pid]["location"],
                  "description": postings[pid]["description"][:SNIPPET_CHARS]}
                 for pid in ids[start:start + ctx.batch_size]]
        sends.append(Send("analyse_batch", {"batch_id": b, "postings": batch, "role": req.get("role_title"),
                                            "family": req.get("role_family") or "", "seniority": req.get("seniority")}))
    return sends


def _extract(payload: dict, postings: list[dict]) -> list[dict]:
    result: BatchExtraction = structured(BatchExtraction, tier="fast").invoke([
        SystemMessage(prompts.EXTRACT_SYSTEM.format(role=payload["role"], family=payload["family"] or "as titled")),
        HumanMessage("Postings:\n" + json.dumps(postings, ensure_ascii=False)),
    ])
    wanted = {p["posting_id"] for p in postings}
    return [e.model_dump() for e in result.postings if e.posting_id in wanted]


def analyse_batch(payload: dict) -> dict[str, Any]:
    """One batch -> per-posting extractions. Missing ids get one retry; a failed batch is logged, not fatal."""
    postings = payload["postings"]
    try:
        out = _extract(payload, postings)
        got = {e["posting_id"] for e in out}
        missing = [p for p in postings if p["posting_id"] not in got]
        if missing:
            out += _extract(payload, missing)
        dedup = {e["posting_id"]: e for e in out}
        return {"extractions": list(dedup.values())}
    except Exception as e:
        log.warning("batch %s failed: %s", payload["batch_id"], e)
        return {"warnings": [f"Analysis batch {payload['batch_id'] + 1} failed ({type(e).__name__}); "
                             f"its {len(postings)} postings have no skill data."]}


def merge(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Fan-in: compute every number of the brief in Python from postings + extractions."""
    ctx = runtime.context or RunContext()
    req = state["request"]
    facts = build_facts(
        postings=state.get("postings", {}), relevant_ids=_pool(state, ctx), extractions=state.get("extractions", []),
        request=req, plan=state.get("plan", {}), market_totals=state.get("market_totals", {}),
        target_currency=req.get("currency") or "", shortfall=bool(state.get("shortfall")),
        now=datetime.now(timezone.utc))
    return {"facts": facts, "assumptions": facts.pop("assumptions"), "warnings": facts.pop("warnings")}
