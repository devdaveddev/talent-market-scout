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
    raw_request: str
    user_id: str

    preferences: dict[str, Any]
    request: dict[str, Any]
    pending_questions: list[dict]
    clarify_rounds: int
    qa_log: list[dict]
    unsupported: bool

    plan: dict[str, Any]
    plan_revisions: int

    scout_log: list[AnyMessage]
    tool_calls_this_round: int
    round_calls: list[dict]
    round_changes: list[str]
    postings: dict[str, dict]
    fingerprints: dict[str, str]
    duplicates_removed: int
    market_totals: dict[str, int]
    search_rounds: list[dict]
    fetch_round: int
    relevant_ids: list[str]
    shortfall: bool

    analysis_batches: int
    extractions: Annotated[list[dict], operator.add]
    facts: dict[str, Any]

    brief: dict[str, Any]
    brief_markdown: str

    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
