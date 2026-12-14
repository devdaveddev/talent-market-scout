"""Step 5: write the brief (LLM wording, code-computed numbers) and remember user preferences."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from .. import prompts
from ..analytics import build_facts
from ..config import RunContext
from ..grounding import allowed_numbers, unsupported_numbers
from ..llm import model_label, structured
from ..memory import save_prefs
from ..render import render_markdown
from ..schemas import (QA, BriefNarrative, EvidencePosting, HiringOutlook, Insight, MarketBrief, Recommendations,
                       RunNotes, SalaryBand, SearchRound)
from ..state import ScoutState

log = logging.getLogger(__name__)


def _facts_for_writer(facts: dict) -> dict:
    """What the writer sees: numbers and cards, without posting ids (they are not prose material)."""
    cards = [{k: v for k, v in c.items() if k != "evidence_posting_ids"} for c in facts["cards"]]
    return {"demand": facts["demand"], "compensation": facts["compensation"], "skills": facts["skills"],
            "candidate_titles": facts["candidate_titles"], "outlook": facts["outlook"], "insights": cards}


def _fallback_narrative(facts: dict) -> BriefNarrative:
    d, comp = facts["demand"], facts["compensation"]
    o = facts["outlook"]
    role, loc = facts["role"] or "this role", facts["location"] or facts["country"]
    summary = f"We found {d['relevant_postings']} relevant postings for {role} in {loc}"
    summary += f" from {d['distinct_employers']} employers." if d["relevant_postings"] else "."
    if comp.get("median"):
        summary += f" Published pay has a median of {comp['currency']} {comp['median']:,.0f} a year."
    titles = [t["title"] for t in facts["candidate_titles"]] or [facts["role"] or "—"]
    sig = o["signals"]
    reason = (f"{sig['freshness'] * 100:.0f}% of ads are under 14 days old, {d['distinct_employers']} employers "
              f"are hiring and {d['repost_share'] * 100:.0f}% of ads were re-posted.") if d["relevant_postings"] else \
        "Too few postings were found to judge competition; treat as a thin, specialist market."
    return BriefNarrative(summary=summary,
                          insights=[{"insight_id": c["id"], "statement": c["fallback_statement"]} for c in facts["cards"]],
                          recommended_title=titles[0], alternative_titles=titles[1:3],
                          lead_skills=[s["skill"] for s in facts["skills"]["top"][:5]], outlook_reason=reason)


def _write_narrative(facts: dict, warnings: list[str]) -> tuple[BriefNarrative, list[str]]:
    """LLM wording with a grounding check; returns (narrative, notes)."""
    fallback = _fallback_narrative(facts)
    notes: list[str] = []
    allowed = allowed_numbers(facts)
    writer_facts = _facts_for_writer(facts)
    messages = [SystemMessage(prompts.WRITER_SYSTEM),
                HumanMessage(prompts.WRITER_HUMAN.format(
                    role=facts["role"], location=facts["location"], outlook=facts["outlook"]["rating"],
                    facts=json.dumps(writer_facts, ensure_ascii=False, default=str),
                    ids=[c["id"] for c in facts["cards"]]))]
    narrative: BriefNarrative | None = None
    bad: dict[str, list[float]] = {}
    for attempt in range(2):
        try:
            narrative = structured(BriefNarrative).invoke(messages)
        except Exception as e:
            warnings.append(f"Brief writer failed ({type(e).__name__}); used template wording.")
            return fallback, notes
        texts = {"summary": narrative.summary, "outlook_reason": narrative.outlook_reason,
                 **{f"insight:{i.insight_id}": i.statement for i in narrative.insights}}
        bad = {k: v for k, t in texts.items() if (v := unsupported_numbers(t, allowed))}
        if not bad:
            break
        messages += [AIMessage(content=narrative.model_dump_json()),
                     HumanMessage(prompts.WRITER_RETRY.format(violations=json.dumps(bad)))]
    assert narrative is not None
    if bad:
        notes.append("Replaced writer text that contained numbers not found in the data: " + ", ".join(bad))
        if "summary" in bad:
            narrative.summary = fallback.summary
        if "outlook_reason" in bad:
            narrative.outlook_reason = fallback.outlook_reason
        for ins in narrative.insights:
            if f"insight:{ins.insight_id}" in bad:
                ins.statement = next(c["fallback_statement"] for c in facts["cards"] if c["id"] == ins.insight_id)
    titles = [t["title"] for t in facts["candidate_titles"]]
    if titles and narrative.recommended_title not in titles:
        narrative.recommended_title = fallback.recommended_title
    skills = {s["skill"].lower(): s["skill"] for s in facts["skills"]["top"]}
    lead = [skills[s.lower()] for s in narrative.lead_skills if s.lower() in skills]
    narrative.lead_skills = lead[:6] or fallback.lead_skills
    return narrative, notes


def _empty_facts(state: ScoutState) -> dict:
    req = state.get("request", {})
    return build_facts(postings={}, relevant_ids=[], extractions=[], request=req, plan=state.get("plan", {}),
                       market_totals={}, target_currency=req.get("currency") or "", shortfall=True)


def write_brief(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    warnings: list[str] = []
    facts = state.get("facts")
    if not facts:
        facts = _empty_facts(state)
        facts.pop("assumptions"), facts.pop("warnings")
    if facts["counts"]["relevant"]:
        narrative, notes = _write_narrative(facts, warnings)
    else:
        narrative, notes = _fallback_narrative(facts), []
        if state.get("unsupported"):
            narrative.summary = ("No search was run: the request could not be resolved to a job title and a "
                                 "country covered by the jobs data source. See the run notes.")
            narrative.outlook_reason = "Not assessed: no postings were searched."
    wording = {i.insight_id: i.statement for i in narrative.insights}

    insights = [Insight(id=c["id"], dimension=c["dimension"], statement=wording.get(c["id"], c["fallback_statement"]),
                        confidence=c["confidence"], confidence_reason=c["confidence_reason"],
                        supporting_postings=c["supporting_postings"], evidence_posting_ids=c["evidence_posting_ids"])
                for c in facts["cards"]]

    comp = facts["compensation"]
    band, note = None, "No postings published pay, so no salary band can be recommended."
    seniority_band = comp.get("requested_seniority")
    src = seniority_band or comp
    if comp.get("median"):
        conf = next(c["confidence"] for c in facts["cards"] if c["id"] == "C1")
        band = SalaryBand(currency=comp["currency"], low=src["p25"], median=src["median"], high=src["p75"],
                          based_on_postings=src.get("n", comp["disclosed"]), confidence=conf)
        note = (f"Middle 50% of published annual pay for {seniority_band['level']}-level postings."
                if seniority_band else "Middle 50% of published annual pay across all levels.")
        if conf == "Low":
            note += " Based on few postings: directional only."

    o = facts["outlook"]
    outlook = HiringOutlook(rating=o["rating"], reason=narrative.outlook_reason, tension_score=o["score"],
                            signals=o["signals"], low_evidence=o["low_evidence"])

    req = state.get("request", {})
    postings = state.get("postings", {})
    rounds = [SearchRound(round=r["round"], plan_change=r.get("plan_change", []), queries=[c["query"] for c in r["calls"]],
                          postings_returned=r["returned"], new_unique_postings=r["new"],
                          relevant_after_round=r["relevant_after"]) for r in state.get("search_rounds", [])]
    all_warnings = list(dict.fromkeys(state.get("warnings", []) + warnings + notes))
    run_notes = RunNotes(
        request=state["raw_request"],
        interpreted_as={k: v for k, v in req.items() if v not in (None, "", "unspecified")},
        questions_and_answers=[QA(**q) for q in state.get("qa_log", [])],
        search_plan=state.get("plan", {}), search_rounds=rounds,
        postings_fetched=len(postings) + state.get("duplicates_removed", 0),
        duplicates_removed=state.get("duplicates_removed", 0),
        postings_relevant=len(state.get("relevant_ids", [])), postings_analysed=facts["counts"]["relevant"],
        analysis_batches=state.get("analysis_batches", 0), salary_postings_used=comp.get("disclosed", 0),
        shortfall=bool(state.get("shortfall")) or state.get("unsupported", False),
        assumptions=list(dict.fromkeys(state.get("assumptions", []))), warnings=all_warnings,
        data_source=_data_source(postings),
        model=model_label(), generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    cited = {pid for c in facts["cards"] for pid in c["evidence_posting_ids"]}
    evidence = [EvidencePosting(id=pid, title=postings[pid]["title"], company=postings[pid]["company"],
                                location=postings[pid]["location"], created=postings[pid].get("created"),
                                url=postings[pid].get("url"))
                for pid in facts.get("pool_ids", []) if pid in cited and pid in postings]

    brief = MarketBrief(
        role=req.get("role_title") or state["raw_request"],
        location=", ".join(x for x in [req.get("location"), facts.get("country")] if x) or "unknown",
        summary=narrative.summary, insights=insights,
        recommendations=Recommendations(job_title=narrative.recommended_title,
                                        alternative_titles=narrative.alternative_titles[:3], salary_band=band,
                                        salary_note=note, lead_skills=narrative.lead_skills),
        hiring_outlook=outlook, run_notes=run_notes, evidence=evidence)
    data = brief.model_dump(mode="json")
    data["market_detail"] = {"demand": facts["demand"], "compensation": comp, "skills": facts["skills"]}
    return {"brief": data, "brief_markdown": render_markdown(data)}


def remember(state: ScoutState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Write long-term preferences to the Store for the next run of this user."""
    req = state.get("request", {})
    prefs_before = state.get("preferences", {})
    explicit = req.get("currency") if req.get("currency") != prefs_before.get("currency") else None
    save_prefs(runtime.store, state.get("user_id", "default"), explicit_currency=explicit,
               country_code=req.get("country_code"), max_days_old=(state.get("plan") or {}).get("max_days_old"),
               request_text=state["raw_request"])
    return {}


def _data_source(postings: dict) -> str:
    names = {"Adzuna": "Adzuna Jobs API", "JSearch": "JSearch (Google for Jobs)"}
    used = sorted({p.get("source", "Adzuna") for p in postings.values()}) or ["Adzuna"]
    return " and ".join(names.get(u, u) for u in used)
