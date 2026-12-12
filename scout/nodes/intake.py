"""Steps 1-2: intake the request and, if it is ambiguous, pause to ask the user."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from .. import config, prompts
from ..config import RunContext
from ..llm import structured
from ..memory import load_prefs
from ..schemas import Ambiguity, ParsedRequest
from ..state import ScoutState

log = logging.getLogger(__name__)

POPULAR_COUNTRIES = ["United States (us)", "United Kingdom (gb)", "India (in)", "Germany (de)"]


def _answers_text(state: ScoutState) -> str:
    qa = [q for q in state.get("qa_log", []) if q["stage"] == "clarify"]
    return "\n".join(f"- Q: {q['question']}\n  A: {q['answer']}" for q in qa) or "(none)"


def _fallback_parse(raw: str, prefs: dict) -> ParsedRequest:
    """Used only if the LLM is unavailable: 'role, location' split on the first comma."""
    role, _, place = raw.partition(",")
    country = prefs.get("last_country")
    return ParsedRequest(role_title=role.strip() or None, location=place.strip() or None,
                         country_code=country, location_scope="unknown", ambiguities=[])


def intake(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Parse the request (re-run after every clarification round) and list what is still unclear."""
    ctx = runtime.context or RunContext()
    prefs = load_prefs(runtime.store, state.get("user_id", "default"))
    warnings: list[str] = []
    try:
        parsed: ParsedRequest = structured(ParsedRequest).invoke([
            SystemMessage(prompts.INTAKE_SYSTEM.format(countries=", ".join(
                f"{n} ({c})" for c, n in config.COUNTRY_NAMES.items()))),
            HumanMessage(prompts.INTAKE_HUMAN.format(request=state["raw_request"], answers=_answers_text(state),
                                                     preferences=json.dumps(prefs) if prefs else "(none)")),
        ])
    except Exception as e:  # model down or unusable output: keep going with a naive parse
        log.warning("intake LLM failed: %s", e)
        warnings.append(f"Request parsing fell back to a simple 'role, location' split ({type(e).__name__}).")
        parsed = _fallback_parse(state["raw_request"], prefs)

    if parsed.country_code:
        parsed.country_code = parsed.country_code.lower().strip()
    ambiguities: list[Ambiguity] = list(parsed.ambiguities)

    # Deterministic checks the model cannot talk its way around.
    if not parsed.role_title and not any(a.field == "role" for a in ambiguities):
        ambiguities.insert(0, Ambiguity(field="role", why="No job title could be identified.",
                                        question="Which job title should I research?", options=[],
                                        default_assumption="(cannot assume a role)"))
    if parsed.country_code not in config.ADZUNA_COUNTRIES and not any(a.field == "location" for a in ambiguities):
        ambiguities.append(Ambiguity(
            field="location", why="The jobs data source needs a supported country.",
            question=f"Which country is '{parsed.location or 'the location'}' in? The data covers: "
                     + ", ".join(config.COUNTRY_NAMES.values()) + ".",
            options=POPULAR_COUNTRIES, default_assumption="your most recent country, if any"))
    ambiguities = ambiguities[:3]

    rounds = state.get("clarify_rounds", 0)
    assumptions: list[str] = []
    unsupported = False
    if ambiguities and rounds >= ctx.max_clarify_rounds:
        # Asked enough: stop pausing, proceed on stated defaults, and say so in the brief.
        for a in ambiguities:
            assumptions.append(f"Still unclear after {rounds} round(s) of questions ({a.why}) "
                               f"Assumed: {a.default_assumption}.")
        if parsed.country_code not in config.ADZUNA_COUNTRIES:
            last = prefs.get("last_country")
            if last in config.ADZUNA_COUNTRIES:
                parsed.country_code = last
                assumptions.append(f"Searched {config.COUNTRY_NAMES[last]} (your most recent country).")
            else:
                unsupported = True
                warnings.append("No country covered by the jobs data source could be determined, so no "
                                "postings were searched.")
        if not parsed.role_title:
            unsupported = True
            warnings.append("No job title could be determined, so no postings were searched.")
        ambiguities = []

    if not parsed.currency and prefs.get("currency"):
        parsed.currency = prefs["currency"]
        assumptions.append(f"Reported pay in {parsed.currency}, your saved currency preference.")

    request = parsed.model_dump(exclude={"ambiguities"})
    questions = [dict(a.model_dump(), id=f"q{i + 1}") for i, a in enumerate(ambiguities)]
    return {"request": request, "preferences": prefs, "pending_questions": questions,
            "unsupported": unsupported, "assumptions": assumptions, "warnings": warnings}


def route_after_intake(state: ScoutState) -> str:
    """Decision 1 (conditional edge): request clear?"""
    if state.get("pending_questions"):
        return "clarify"
    if state.get("unsupported"):
        return "write_brief"
    return "plan"


def _answer_for(resume: Any, q: dict, index: int) -> str:
    if isinstance(resume, dict):
        resume = resume.get("answers", resume)
        if isinstance(resume, dict):
            value = resume.get(q["id"], resume.get(q["question"], ""))
            return str(value).strip()
    if isinstance(resume, list):
        return str(resume[index]).strip() if index < len(resume) else ""
    return str(resume or "").strip()  # one free-text answer covers every question


def clarify(state: ScoutState) -> dict[str, Any]:
    """HUMAN-IN-THE-LOOP pause #1.

    interrupt() saves the state through the checkpointer and returns the
    questions to the caller. When the caller invokes the graph again with
    Command(resume=answers) on the same thread_id, this node re-runs from the
    top and interrupt() returns the answers instead of pausing. Nothing before
    interrupt() has side effects, so the re-run is safe.
    """
    questions = state["pending_questions"]
    rounds = state.get("clarify_rounds", 0)
    resume = interrupt({"type": "clarify", "round": rounds + 1, "request": state["raw_request"],
                        "questions": questions})
    qa = [{"stage": "clarify", "question": q["question"],
           "answer": _answer_for(resume, q, i) or "(no answer)"} for i, q in enumerate(questions)]
    return {"qa_log": state.get("qa_log", []) + qa, "clarify_rounds": rounds + 1, "pending_questions": []}
