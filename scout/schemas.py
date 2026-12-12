"""Pydantic schemas.

Two groups:
* LLM output schemas: what the model must return (via with_structured_output).
  These are small on purpose: the model judges and words things, while numbers
  are computed in Python from the postings.
* The final MarketBrief: assembled in code from computed facts + model wording.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unspecified"]
WorkMode = Literal["remote", "hybrid", "onsite", "unspecified"]


def _drop_defaults(schema: dict) -> None:
    """Strict JSON-schema modes (e.g. OpenAI structured outputs) reject 'default'.

    Python-side defaults still apply; the model is simply asked to fill every field.
    """
    for prop in schema.get("properties", {}).values():
        prop.pop("default", None)


class LLMOutput(BaseModel):
    """Base for every schema an LLM must return."""
    model_config = ConfigDict(json_schema_extra=_drop_defaults)


# ---------------------------------------------------------------- intake

class Ambiguity(LLMOutput):
    field: Literal["role", "location", "seniority", "work_mode", "other"]
    why: str = Field(description="Why this matters for the search, in one short sentence.")
    question: str = Field(description="One targeted question for the user.")
    options: list[str] = Field(default_factory=list, description="2-4 likely answers the user can pick.")
    default_assumption: str = Field(description="What to assume if the user cannot answer.")


class ParsedRequest(LLMOutput):
    role_title: str | None = Field(description="Specific job title to search, e.g. 'Data Analyst'. Null if unknown.")
    role_family: str | None = Field(default=None, description="Occupation family, e.g. 'software engineering'.")
    location: str | None = Field(description="Place as the user means it, e.g. 'Bangalore' or 'Austin, TX'.")
    location_scope: Literal["city", "region", "country", "remote", "unknown"] = "unknown"
    country_code: str | None = Field(default=None, description="ISO 3166 alpha-2, lowercase, e.g. 'in', 'us', 'gb'.")
    seniority: Seniority = "unspecified"
    work_mode: WorkMode = "unspecified"
    currency: str | None = Field(default=None, description="ISO 4217 code ONLY if the user asked for one.")
    other_details: str | None = None
    ambiguities: list[Ambiguity] = Field(default_factory=list, description="Only ambiguities that would change the search results. Empty when the request is clear.")


# ---------------------------------------------------------------- planning

class SearchPlan(LLMOutput):
    title_variants: list[str] = Field(description="1-6 job titles employers actually use for this role, primary first.")
    title_exclude_terms: list[str] = Field(default_factory=list, description="Words that mark a posting title as a different occupation (e.g. 'civil' for software engineers).")
    country_code: str
    where: str = Field(default="", description="Adzuna 'where' value: a city/region name, or '' for the whole country.")
    distance_km: int | None = Field(default=None, description="Radius around 'where' in km, or null.")
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = 150
    rationale: str = Field(default="", description="One or two sentences on why this plan fits the request.")


class BroadenedPlan(LLMOutput):
    plan: SearchPlan
    changes: list[str] = Field(description="Each change made versus the previous plan, in plain words.")


# ---------------------------------------------------------------- analysis

class PostingExtraction(LLMOutput):
    posting_id: str
    relevant: bool = Field(description="False if the ad is clearly a different occupation from the target role.")
    seniority: Seniority = "unspecified"
    work_mode: WorkMode = "unspecified"
    skills: list[str] = Field(default_factory=list, description="Up to 12 concrete skills/tools named in the ad, canonical names.")
    pay_period: Literal["hourly", "daily", "monthly", "annual", "none"] = "none"


class BatchExtraction(LLMOutput):
    postings: list[PostingExtraction]


# ---------------------------------------------------------------- brief writing

class InsightWording(LLMOutput):
    insight_id: str
    statement: str = Field(description="One sentence that states the finding with its numbers, using ONLY numbers given in the facts.")


class BriefNarrative(LLMOutput):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightWording]
    recommended_title: str = Field(description="Pick from the candidate titles provided.")
    alternative_titles: list[str] = Field(default_factory=list)
    lead_skills: list[str] = Field(description="3-6 skills to lead the job description with, picked from the provided skill list.")
    outlook_reason: str = Field(description="One line explaining the given hiring outlook using the given signals.")


# ---------------------------------------------------------------- final brief

class Insight(BaseModel):
    id: str
    dimension: Literal["demand", "compensation", "skills", "market"]
    statement: str
    confidence: Confidence
    confidence_reason: str
    supporting_postings: int
    evidence_posting_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    low: float = Field(description="25th percentile")
    median: float
    high: float = Field(description="75th percentile")
    based_on_postings: int
    confidence: Confidence


class Recommendations(BaseModel):
    job_title: str
    alternative_titles: list[str] = Field(default_factory=list)
    salary_band: SalaryBand | None
    salary_note: str
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str
    tension_score: float
    signals: dict[str, float]
    low_evidence: bool


class QA(BaseModel):
    stage: Literal["clarify", "plan_review"]
    question: str
    answer: str


class SearchRound(BaseModel):
    round: int
    plan_change: list[str] = Field(default_factory=list)
    queries: list[str]
    postings_returned: int
    new_unique_postings: int
    relevant_after_round: int


class RunNotes(BaseModel):
    request: str
    interpreted_as: dict
    questions_and_answers: list[QA]
    search_plan: dict
    search_rounds: list[SearchRound]
    postings_fetched: int
    duplicates_removed: int
    postings_relevant: int
    postings_analysed: int
    analysis_batches: int
    salary_postings_used: int
    shortfall: bool
    assumptions: list[str]
    warnings: list[str]
    data_source: str = "Adzuna Jobs API"
    model: str
    generated_at: str


class EvidencePosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    created: str | None
    url: str | None


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    evidence: list[EvidencePosting]
