"""The graph state.

Values are plain JSON-like dicts/lists (Pydantic models are dumped before they go
into state) so every checkpoint can be inspected and serialised without custom
types. Fields with an `Annotated[..., reducer]` are merged across nodes; all
other fields are overwritten by whichever node returns them.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage


class ScoutState(TypedDict, total=False):
    # --- input ------------------------------------------------------------
    raw_request: str                 # the hiring request exactly as typed
    user_id: str                     # namespace for long-term memory

    # --- intake / clarification --------------------------------------------
    preferences: dict[str, Any]      # loaded from the LangGraph Store (currency, country, ...)
    request: dict[str, Any]          # ParsedRequest: role, location, country, seniority, currency
    pending_questions: list[dict]    # Ambiguity objects waiting for the user (empty = request clear)
    clarify_rounds: int              # how many times we paused to ask (capped by RunContext)
    qa_log: list[dict]               # every question asked and answer given (both pauses)
    unsupported: bool                # no searchable country after clarification: skip to the brief

    # --- planning ---------------------------------------------------------
    plan: dict[str, Any]             # current SearchPlan
    plan_revisions: int              # edits made at the plan-review pause

    # --- sourcing (tool-calling loop) -------------------------------------
    scout_log: list[AnyMessage]      # the scout LLM's conversation for the CURRENT fetch round
    tool_calls_this_round: int       # API budget used in this round
    round_calls: list[dict]          # the tool calls of the current round (query, returned, new)
    round_changes: list[str]         # what the last broaden step changed in the plan
    postings: dict[str, dict]        # deduplicated postings, keyed by Adzuna id
    fingerprints: dict[str, str]     # title+company+city fingerprint -> kept posting id (dedupe)
    duplicates_removed: int
    market_totals: dict[str, int]    # Adzuna's total match count per query (market-wide volume)
    search_rounds: list[dict]        # per-round log for run notes
    fetch_round: int                 # 0 = first fetch, 1-2 = broadened retries
    relevant_ids: list[str]          # postings whose titles match the plan
    shortfall: bool                  # still below min_relevant after the last allowed retry

    # --- analysis (fan-out / fan-in) --------------------------------------
    analysis_batches: int
    extractions: Annotated[list[dict], operator.add]   # PostingExtraction dicts from every batch
    facts: dict[str, Any]            # deterministic market facts + evidence cards

    # --- output -----------------------------------------------------------
    brief: dict[str, Any]            # MarketBrief (JSON)
    brief_markdown: str

    # --- notes collected along the way (appended by any node) -------------
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
