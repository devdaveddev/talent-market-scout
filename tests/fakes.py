"""Offline stand-ins for the LLM and the jobs API, so graph routing can be tested without keys.

They are deliberately dumb: they exist to drive every branch of the graph, not to
imitate a model's quality.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from scout.jobs_api import JobsAPIError
from scout.schemas import (BatchExtraction, BriefNarrative, BroadenedPlan, ParsedRequest, PostingExtraction,
                           SearchPlan)

SKILL_POOL = ["SQL", "Python", "Excel", "Power BI", "Tableau", "Postgres", "PostgreSQL", "AWS"]


class FakeJobs:
    """Returns `per_query` postings per call (a fixed list of titles), optionally failing."""

    def __init__(self, per_query: int = 50, fail_kind: str | None = None, title: str = "Data Analyst",
                 hourly: bool = False):
        self.per_query, self.fail_kind, self.title, self.hourly = per_query, fail_kind, title, hourly
        self.calls: list[dict] = []

    def search(self, *, country, what, where="", page=1, max_days_old=30, distance_km=None):
        self.calls.append({"country": country, "what": what, "where": where, "page": page, "max_days_old": max_days_old})
        if self.fail_kind:
            raise JobsAPIError(self.fail_kind, f"simulated {self.fail_kind}")
        now = datetime.now(timezone.utc)
        out = []
        for i in range(self.per_query):
            n = f"{what}-{where}-{page}-{max_days_old}-{i}"
            sal = (30 + i % 20) if self.hourly else (600_000 + 20_000 * (i % 25))
            out.append({
                "id": str(abs(hash(n)) % 10**12), "title": f"Senior {self.title}" if i % 3 == 0 else self.title,
                "company": f"Company {page}-{max_days_old}-{i % max(45, self.per_query - 5)}", "location": f"{where or 'Country'}, Somewhere",
                "area": [], "created": (now - timedelta(days=i % 40)).isoformat(),
                "salary_min": sal if i % 2 == 0 else None, "salary_max": sal * 1.2 if i % 2 == 0 else None,
                "salary_is_predicted": i % 10 == 9, "contract_time": None, "contract_type": None,
                "category": "IT", "description": f"We need {SKILL_POOL[i % 8]} and {SKILL_POOL[(i + 3) % 8]} skills."
                + (" Pay per hour." if self.hourly else ""),
                "url": f"https://example.test/{i}", "country": country, "repost_count": 0,
            })
        return {"total": self.per_query * 7, "postings": out}


def _text(messages) -> str:
    return "\n".join(str(m.content) for m in messages)


class FakeLLM:
    """Implements the two entry points the nodes use: structured(schema) and chat_model().bind_tools()."""

    def __init__(self, hallucinate_once: bool = False, fail_extraction: bool = False):
        self.hallucinate_once = hallucinate_once
        self.fail_extraction = fail_extraction
        self.writer_calls = 0

    # ---- structured(schema, tier) -------------------------------------
    def structured(self, schema, tier: str = "main"):
        return RunnableLambda(lambda msgs: self._respond(schema, msgs))

    def _respond(self, schema, msgs):
        text = _text(msgs)
        if schema is ParsedRequest:
            return self._parse(text)
        if schema is SearchPlan:
            req = json.loads(re.search(r"Interpreted request: (\{.*\})", text).group(1))
            return SearchPlan(title_variants=[req["role_title"]], country_code=req["country_code"],
                              where=req["location"] or "", max_days_old=30)
        if schema is BroadenedPlan:
            plan = json.loads(re.search(r"Current plan: (\{.*\})", text).group(1))
            p = SearchPlan.model_validate(plan)
            p.max_days_old = 90
            return BroadenedPlan(plan=p, changes=["Widened the time window to 90 days."])
        if schema is BatchExtraction:
            if self.fail_extraction:
                raise ValueError("malformed")
            posts = json.loads(text.split("Postings:\n", 1)[1])
            return BatchExtraction(postings=[PostingExtraction(
                posting_id=p["posting_id"], relevant=True,
                seniority="senior" if p["title"].startswith("Senior") else "mid", work_mode="hybrid",
                skills=re.findall(r"need (.+?) and (.+?) skills", p["description"])[0]) for p in posts])
        if schema is BriefNarrative:
            self.writer_calls += 1
            ids = re.findall(r"'([DCSM]\d)'", text.split("Insight ids to word:")[1])
            titles = re.findall(r'"title": "([^"]+)"', text)
            bogus = self.hallucinate_once and self.writer_calls == 1
            return BriefNarrative(summary="The market has 4321987 openings." if bogus else "A steady market.",
                                  insights=[{"insight_id": i, "statement": f"Insight {i}."} for i in ids],
                                  recommended_title=titles[0] if titles else "X", lead_skills=["SQL", "Python", "Nope"],
                                  outlook_reason="Many employers are hiring.")
        raise AssertionError(f"unexpected schema {schema}")

    def _parse(self, text: str) -> ParsedRequest:
        req = re.search(r"Hiring request: (.*)", text).group(1)
        answered = "A: " in text
        if "Engineer, Texas" in req:
            if not answered:
                return ParsedRequest(role_title=None, location="Texas", location_scope="region", country_code="us",
                                     ambiguities=[
                                         {"field": "role", "why": "Engineer is many jobs.", "question": "Which engineer?",
                                          "options": ["Software", "Civil"], "default_assumption": "Software Engineer"},
                                         {"field": "location", "why": "Texas is big.", "question": "All of Texas or a city?",
                                          "options": ["All of Texas", "Austin"], "default_assumption": "All of Texas"}])
            if "A: whatever" in text:  # vague answer: still unclear
                return ParsedRequest(role_title=None, location="Texas", country_code="us", ambiguities=[
                    {"field": "role", "why": "Still unclear.", "question": "Software or civil?", "options": [],
                     "default_assumption": "Software Engineer"}])
            return ParsedRequest(role_title="Software Engineer", location="Austin", location_scope="city",
                                 country_code="us", ambiguities=[])
        if "Atlantis" in req:
            return ParsedRequest(role_title="Diver", location="Atlantis", country_code=None)
        role, _, loc = req.partition(",")
        cur = "USD" if "USD" in req else None
        return ParsedRequest(role_title=role.strip(), location=loc.replace("in USD", "").strip(),
                             location_scope="city", country_code="in", currency=cur)

    # ---- chat_model(tier).bind_tools(...) -----------------------------
    def chat_model(self, tier: str = "main"):
        return self

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        tool_msgs = [m for m in messages if m.type == "tool"]
        plan = json.loads(re.search(r"Search plan: (\{.*\})", _text(messages)).group(1))
        if len(tool_msgs) >= 2:
            return AIMessage(content="Enough collected.")
        page = len(tool_msgs) + 1
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": f"c{page}-{plan['max_days_old']}", "args": {
            "what": plan["title_variants"][0], "country": "zz", "where": plan["where"],
            "max_days_old": plan["max_days_old"], "page": page}}])
