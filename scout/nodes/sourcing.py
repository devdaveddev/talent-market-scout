"""Step 3b: fetch postings. A tool-calling loop (scout <-> tools) plus the 'enough postings?' gate."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime

from .. import prompts
from ..analytics import RELEVANCE_THRESHOLD, merge_postings, title_relevance
from ..config import RunContext
from ..llm import chat_model
from ..state import ScoutState
from ..tools import search_jobs

log = logging.getLogger(__name__)


def _queries_done(state: ScoutState) -> list[str]:
    past = [c["query"] for r in state.get("search_rounds", []) for c in r.get("calls", [])]
    return past + [c["query"] for c in state.get("round_calls", [])]


def _fallback_calls(state: ScoutState) -> AIMessage:
    """If the scout model is unavailable, issue page 1 of every title variant not yet searched."""
    plan = state["plan"]
    done = set(_queries_done(state))
    calls = []
    for i, title in enumerate(plan["title_variants"]):
        args = {"what": title, "country": plan["country_code"], "where": plan.get("where", ""),
                "max_days_old": plan.get("max_days_old", 30), "page": 1, "distance_km": plan.get("distance_km") or 0}
        if _query_key(args) not in done:
            calls.append({"name": "search_jobs", "args": args, "id": f"fallback-{state.get('fetch_round', 0)}-{i}"})
    return AIMessage(content="" if calls else "Fallback search complete.", tool_calls=calls)


def _query_key(args: dict) -> str:
    return (f"{args.get('what')} | {args.get('where') or args.get('country', '').upper()} | "
            f"p{args.get('page', 1)} | {args.get('max_days_old', 30)}d")


def scout(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """The model decides which searches to run next (titles, pages), or decides to stop."""
    ctx = runtime.context or RunContext()
    plan = state["plan"]
    history = list(state.get("scout_log") or [])
    if not history:
        history = [SystemMessage(prompts.SCOUT_SYSTEM.format(budget=ctx.tool_calls_per_round)),
                   HumanMessage(prompts.SCOUT_HUMAN.format(plan=json.dumps(plan), target=plan["target_postings"],
                                                           have=len(state.get("postings", {})),
                                                           done=_queries_done(state) or "(none)"))]
    warnings = []
    try:
        ai = chat_model("main").bind_tools([search_jobs]).invoke(history)
    except Exception as e:
        log.warning("scout LLM failed: %s", e)
        warnings.append(f"Scout model unavailable ({type(e).__name__}); searched each planned title once instead.")
        ai = _fallback_calls(state)
    return {"scout_log": history + [ai], "warnings": warnings}


def route_scout(state: ScoutState, runtime: Runtime[RunContext]) -> str:
    """Keep calling tools while the model asks for them and budget remains."""
    ctx = runtime.context or RunContext()
    last = state["scout_log"][-1]
    if isinstance(last, AIMessage) and last.tool_calls and state.get("tool_calls_this_round", 0) < ctx.tool_calls_per_round:
        return "tools"
    return "assess"


def tools(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Execute the model's tool calls, dedupe the postings into state, and report yield back to the model."""
    ctx = runtime.context or RunContext()
    plan = state["plan"]
    ai: AIMessage = state["scout_log"][-1]
    postings = dict(state.get("postings", {}))
    fingerprints = dict(state.get("fingerprints", {}))
    totals = dict(state.get("market_totals", {}))
    dups_total = state.get("duplicates_removed", 0)
    used = state.get("tool_calls_this_round", 0)
    round_calls = list(state.get("round_calls", []))
    messages: list[ToolMessage] = []
    warnings: list[str] = []

    for call in ai.tool_calls:
        if call["name"] != "search_jobs":
            messages.append(ToolMessage(content=f"Unknown tool {call['name']}", tool_call_id=call["id"]))
            continue
        if used >= ctx.tool_calls_per_round:
            messages.append(ToolMessage(content="Skipped: tool budget for this round is used up.", tool_call_id=call["id"]))
            continue
        args = dict(call["args"])
        args["country"] = plan["country_code"]
        used += 1
        result: ToolMessage = search_jobs.invoke({"name": "search_jobs", "args": args, "id": call["id"], "type": "tool_call"})
        artifact = result.artifact or {}
        key = _query_key(args)
        added, dups = merge_postings(postings, fingerprints, artifact.get("postings", []), key)
        dups_total += dups
        if artifact.get("total") and args.get("what", "").lower() == plan["title_variants"][0].lower():
            totals[key] = artifact["total"]
        round_calls.append({"query": key, "returned": len(artifact.get("postings", [])), "new": added,
                            "error": artifact.get("error")})
        if artifact.get("fallback_reason"):
            warnings.append(f"Adzuna was unavailable ({artifact['fallback_reason']}), so postings came from "
                            "JSearch (Google for Jobs). JSearch gives no market-wide ad count, so the volume signal is weaker.")
        messages.append(ToolMessage(
            content=f"{result.content}\nKept {added} new unique postings ({dups} duplicates dropped). "
                    f"Unique total now {len(postings)} of target {plan['target_postings']}. "
                    f"Tool calls used this round: {used}/{ctx.tool_calls_per_round}.",
            tool_call_id=call["id"]))

    return {"scout_log": state["scout_log"] + messages, "postings": postings, "fingerprints": fingerprints,
            "market_totals": totals, "duplicates_removed": dups_total, "tool_calls_this_round": used,
            "round_calls": round_calls, "warnings": warnings}


def assess(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Score title relevance for every posting and log the round. Routing happens in route_coverage."""
    ctx = runtime.context or RunContext()
    plan = state["plan"]
    postings = state.get("postings", {})
    relevant = [pid for pid, p in postings.items()
                if title_relevance(p["title"], plan["title_variants"], plan.get("title_exclude_terms", []))
                >= RELEVANCE_THRESHOLD]
    calls = state.get("round_calls", [])
    rnd = {"round": state.get("fetch_round", 0), "plan_change": state.get("round_changes", []), "calls": calls,
           "returned": sum(c["returned"] for c in calls), "new": sum(c["new"] for c in calls),
           "relevant_after": len(relevant)}
    update: dict[str, Any] = {"relevant_ids": relevant, "search_rounds": state.get("search_rounds", []) + [rnd]}
    errors = [c["error"] for c in calls if c.get("error")]
    if errors:
        update["warnings"] = [f"Jobs API errors in round {rnd['round']}: " + ", ".join(sorted(set(errors)))
                              + " (handled; the run continued with what was retrieved)."]
    last_try = state.get("fetch_round", 0) >= ctx.max_broaden
    if len(relevant) < ctx.min_relevant and last_try:
        update["shortfall"] = True
        update["assumptions"] = [f"Only {len(relevant)} relevant postings after {ctx.max_broaden} broadened "
                                 f"searches (wanted {ctx.min_relevant}); the brief uses what was found."]
    return update


def route_coverage(state: ScoutState, runtime: Runtime[RunContext]) -> str:
    """Decision 2 (conditional edge): enough postings? Else broaden, at most max_broaden times."""
    ctx = runtime.context or RunContext()
    if len(state.get("relevant_ids", [])) >= ctx.min_relevant:
        return "prepare_analysis"
    if state.get("fetch_round", 0) < ctx.max_broaden:
        return "broaden"
    return "prepare_analysis"
