"""Drive the graph: start a run, stream progress, stop at interrupts, resume with answers.

Shared by the CLI and the web app. One graph instance (with its checkpointer
and store) lives for the process; each run is a thread_id.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from typing import Any, Iterator

from langgraph.types import Command

from .config import RunContext
from .graph import build_graph
from .memory import open_store


def _summary(node: str, update: dict[str, Any]) -> str:
    u = update or {}
    if node == "intake":
        req = u.get("request", {})
        q = len(u.get("pending_questions", []))
        base = f"Parsed: {req.get('role_title')} · {req.get('location')} ({req.get('country_code')})"
        return base + (f" · {q} question(s) to ask" if q else " · request is clear")
    if node == "clarify":
        return "Answers received, re-reading the request"
    if node == "plan":
        p = u.get("plan", {})
        return f"Plan: {p.get('title_variants')} in '{p.get('where') or 'whole country'}', last {p.get('max_days_old')} days"
    if node == "scout":
        msgs = u.get("scout_log", [])
        last = msgs[-1] if msgs else None
        calls = getattr(last, "tool_calls", None) or []
        if calls:
            return "Model requested: " + "; ".join(f"{c['args'].get('what')} p{c['args'].get('page', 1)}" for c in calls)
        text = (last.text if last is not None else "").strip()  # .text joins content blocks (Responses API)
        return "Model stopped searching" + (f": {text[:120]}" if text else "")
    if node == "tools":
        rc = u.get("round_calls", [])
        return f"Fetched; {len(u.get('postings', {}))} unique postings so far" + (
            f" (last call +{rc[-1]['new']} new)" if rc else "")
    if node == "assess":
        r = (u.get("search_rounds") or [{}])[-1]
        return f"Round {r.get('round')}: {r.get('relevant_after')} relevant postings"
    if node == "broaden":
        return "Broadened: " + "; ".join(u.get("round_changes", []))
    if node == "prepare_analysis":
        return f"Analysing in {u.get('analysis_batches', 0)} parallel batch(es)"
    if node == "analyse_batch":
        return f"Batch done: {len(u.get('extractions', []))} postings extracted" if "extractions" in u else "Batch failed (logged)"
    if node == "merge":
        f = u.get("facts", {})
        return f"Computed facts: {f.get('counts', {}).get('relevant')} postings, outlook {f.get('outlook', {}).get('rating')}"
    if node == "write_brief":
        return "Brief written"
    if node == "remember":
        return "Saved preferences to long-term memory"
    return ""


class ScoutRunner:
    def __init__(self, store=None, checkpointer=None):
        self.store = store if store is not None else open_store()
        self.graph = build_graph(checkpointer=checkpointer, store=self.store)
        self.contexts: dict[str, RunContext] = {}

    def start(self, request: str, user_id: str = "default", ctx: RunContext | None = None,
              thread_id: str | None = None) -> tuple[str, Iterator[dict]]:
        thread_id = thread_id or uuid.uuid4().hex[:12]
        self.contexts[thread_id] = ctx or RunContext()
        inp = {"raw_request": request, "user_id": user_id}
        return thread_id, self._stream(thread_id, inp)

    def resume(self, thread_id: str, value: Any) -> Iterator[dict]:
        return self._stream(thread_id, Command(resume=value))

    def _stream(self, thread_id: str, inp: Any) -> Iterator[dict]:
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}
        ctx = self.contexts.get(thread_id, RunContext())
        for chunk in self.graph.stream(inp, config=config, context=ctx, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    yield {"type": "interrupt", "thread_id": thread_id, "payload": update[0].value}
                    return
                yield {"type": "node", "node": node, "summary": _summary(node, update or {})}
        state = self.graph.get_state(config).values
        yield {"type": "done", "thread_id": thread_id, "brief": state.get("brief"),
               "markdown": state.get("brief_markdown"), "context": asdict(ctx)}
