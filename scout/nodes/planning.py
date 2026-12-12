"""Step 3a: draft the search plan, optionally let the user approve/edit it, and broaden it on retries."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from .. import prompts
from ..config import RunContext
from ..llm import structured
from ..schemas import BroadenedPlan, SearchPlan
from ..state import ScoutState

log = logging.getLogger(__name__)
MAX_PLAN_REVISIONS = 3


def _sanitise(plan: SearchPlan, state: ScoutState, ctx: RunContext) -> dict[str, Any]:
    """Code-level guarantees on top of whatever the model proposed."""
    req = state["request"]
    variants: list[str] = []
    for t in [req.get("role_title") or ""] + list(plan.title_variants):
        t = t.strip()
        if t and t.lower() not in {v.lower() for v in variants}:
            variants.append(t)
    plan.title_variants = variants[:6]
    plan.country_code = req["country_code"]            # the country is the user's call, never the model's
    plan.max_days_old = max(1, min(plan.max_days_old, 365))
    plan.target_postings = ctx.target_postings
    plan.title_exclude_terms = [t for t in plan.title_exclude_terms
                                if t.lower() not in (req.get("role_title") or "").lower()][:6]
    return plan.model_dump()


def _fallback_plan(state: ScoutState, ctx: RunContext) -> SearchPlan:
    req = state["request"]
    where = req.get("location") or ""
    if req.get("location_scope") in ("country", "remote"):
        where = ""
    return SearchPlan(title_variants=[req.get("role_title") or ""], country_code=req["country_code"],
                      where=where, max_days_old=state.get("preferences", {}).get("max_days_old", 30),
                      target_postings=ctx.target_postings, rationale="Default plan (planner unavailable).")


def plan(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context or RunContext()
    answers = [f"{q['question']} -> {q['answer']}" for q in state.get("qa_log", [])]
    warnings = []
    try:
        draft = structured(SearchPlan).invoke([
            SystemMessage(prompts.PLAN_SYSTEM.format(target=ctx.target_postings)),
            HumanMessage(prompts.PLAN_HUMAN.format(request=json.dumps(state["request"]), answers=answers or "(none)")),
        ])
    except Exception as e:
        log.warning("planner failed: %s", e)
        warnings.append(f"Search planner unavailable ({type(e).__name__}); used a default single-title plan.")
        draft = _fallback_plan(state, ctx)
    return {"plan": _sanitise(draft, state, ctx), "warnings": warnings, "fetch_round": 0,
            "scout_log": [], "tool_calls_this_round": 0, "round_calls": [], "round_changes": []}


def route_after_plan(state: ScoutState, runtime: Runtime[RunContext]) -> str:
    return "review_plan" if (runtime.context or RunContext()).review_plan else "scout"


def review_plan(state: ScoutState, runtime: Runtime[RunContext]) -> Command[Literal["scout", "review_plan"]]:
    """HUMAN-IN-THE-LOOP pause #2 (optional): approve or edit the plan before any API call.

    Resume with: "approve" | {"action": "approve"} | {"action": "edit", "plan": {...fields}} |
    any other text, read as an instruction ("add BI Analyst, last 60 days") that the LLM applies.
    After an edit the node routes back to itself so the user sees the revised plan.
    """
    ctx = runtime.context or RunContext()
    current = state["plan"]
    decision = interrupt({"type": "review_plan", "plan": current, "revision": state.get("plan_revisions", 0)})

    action, payload = "approve", None
    if isinstance(decision, dict):
        action = str(decision.get("action", "approve")).lower()
        payload = decision.get("plan") or decision.get("instruction")
    elif isinstance(decision, str) and decision.strip().lower() not in ("", "approve", "approved", "ok", "yes", "y"):
        action, payload = "edit", decision.strip()

    qa_log = state.get("qa_log", [])
    if action != "edit" or not payload:
        qa = {"stage": "plan_review", "question": "Approve the search plan?", "answer": "approved"}
        return Command(goto="scout", update={"qa_log": qa_log + [qa]})

    revisions = state.get("plan_revisions", 0) + 1
    warnings = []
    try:
        if isinstance(payload, dict):
            revised = SearchPlan.model_validate({**current, **payload})
        else:
            revised = structured(SearchPlan).invoke([
                SystemMessage(prompts.PLAN_REVISE_SYSTEM),
                HumanMessage(prompts.PLAN_REVISE_HUMAN.format(plan=json.dumps(current), instruction=payload)),
            ])
        new_plan = _sanitise(revised, state, ctx)
    except Exception as e:
        warnings.append(f"Could not apply the plan edit '{payload}' ({type(e).__name__}); kept the previous plan.")
        new_plan = current
    qa = {"stage": "plan_review", "question": "Approve the search plan?",
          "answer": f"edit: {payload if isinstance(payload, str) else json.dumps(payload)}"}
    update = {"plan": new_plan, "plan_revisions": revisions, "qa_log": qa_log + [qa], "warnings": warnings}
    if revisions >= MAX_PLAN_REVISIONS:
        update["assumptions"] = [f"Plan accepted after {revisions} edits without a final approval."]
        return Command(goto="scout", update=update)
    return Command(goto="review_plan", update=update)


def _fallback_broaden(plan: dict, retry: int) -> BroadenedPlan:
    p = SearchPlan.model_validate(plan)
    if retry == 1:
        p.max_days_old = min(90, max(p.max_days_old * 2, 60))
        return BroadenedPlan(plan=p, changes=[f"Widened the time window to {p.max_days_old} days."])
    old = p.where
    p.where = ""
    return BroadenedPlan(plan=p, changes=[f"Searched the whole country instead of '{old}'." if old
                                          else "Kept whole-country search; nothing narrower to widen."])


def broaden(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Retry step: widen the plan one rung (time + titles, then geography) and fetch again."""
    ctx = runtime.context or RunContext()
    retry = state.get("fetch_round", 0) + 1
    done = sorted({c["query"] for r in state.get("search_rounds", []) for c in r.get("calls", [])})
    warnings = []
    try:
        result: BroadenedPlan = structured(BroadenedPlan).invoke([
            SystemMessage(prompts.BROADEN_SYSTEM),
            HumanMessage(prompts.BROADEN_HUMAN.format(retry=retry, plan=json.dumps(state["plan"]),
                                                      have=len(state.get("relevant_ids", [])),
                                                      minimum=ctx.min_relevant, done=done)),
        ])
    except Exception as e:
        warnings.append(f"Broadening planner unavailable ({type(e).__name__}); used the fixed broadening rule.")
        result = _fallback_broaden(state["plan"], retry)
    return {"plan": _sanitise(result.plan, state, ctx), "fetch_round": retry, "scout_log": [],
            "tool_calls_this_round": 0, "round_calls": [], "round_changes": result.changes, "warnings": warnings}
