"""The Talent Market Scout graph.

    START → intake ─(request clear?)─┬─ no ──→ clarify ⟲ (interrupt; resumes into intake)
                                     ├─ unresolvable ──→ write_brief
                                     └─ yes ─→ plan ─(review?)─→ review_plan ⟲ (interrupt)
                                                         └────────→ scout ⇄ tools   (model-driven tool calls)
                                                                      ↓
                                     broaden ←─(enough postings?)── assess
                                        └──→ scout          └─ yes / retries used → prepare_analysis
                                                                      ↓ Send × N batches (parallel)
                                                               analyse_batch … → merge → write_brief → remember → END
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from .config import RunContext
from .nodes.analysis import analyse_batch, fan_out, merge, prepare_analysis
from .nodes.brief import remember, write_brief
from .nodes.intake import clarify, intake, route_after_intake
from .nodes.planning import broaden, plan, review_plan, route_after_plan
from .nodes.sourcing import assess, route_coverage, route_scout, scout, tools
from .state import ScoutState


def build_graph(checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None):
    g = StateGraph(ScoutState, context_schema=RunContext)

    g.add_node("intake", intake)
    g.add_node("clarify", clarify)
    g.add_node("plan", plan)
    g.add_node("review_plan", review_plan)
    g.add_node("scout", scout)
    g.add_node("tools", tools)
    g.add_node("assess", assess)
    g.add_node("broaden", broaden)
    g.add_node("prepare_analysis", prepare_analysis)
    g.add_node("analyse_batch", analyse_batch)
    g.add_node("merge", merge)
    g.add_node("write_brief", write_brief)
    g.add_node("remember", remember)

    g.add_edge(START, "intake")
    # Decision 1: request clear?  (clarify loops back into intake with the answers)
    g.add_conditional_edges("intake", route_after_intake, ["clarify", "plan", "write_brief"])
    g.add_edge("clarify", "intake")
    # Optional pause 2: review_plan routes itself with Command(goto=...)
    g.add_conditional_edges("plan", route_after_plan, ["review_plan", "scout"])
    # Tool-calling loop: the model chooses queries until it stops or the budget is spent
    g.add_conditional_edges("scout", route_scout, ["tools", "assess"])
    g.add_edge("tools", "scout")
    # Decision 2: enough postings?  (at most 2 broadened retries)
    g.add_conditional_edges("assess", route_coverage, ["broaden", "prepare_analysis"])
    g.add_edge("broaden", "scout")
    # Parallel batch analysis with Send, fan-in at merge
    g.add_conditional_edges("prepare_analysis", fan_out, ["analyse_batch", "merge"])
    g.add_edge("analyse_batch", "merge")
    g.add_edge("merge", "write_brief")
    g.add_edge("write_brief", "remember")
    g.add_edge("remember", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)


def mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()
