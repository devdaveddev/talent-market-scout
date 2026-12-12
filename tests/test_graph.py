"""End-to-end graph tests with a fake LLM and fake jobs API: every routing branch."""

from scout.config import RunContext
from scout.schemas import MarketBrief

from .conftest import run_to_end
from .fakes import FakeJobs
from scout import jobs_api


def test_clear_request_goes_straight_through(runner, fake_jobs):
    done, interrupts = run_to_end(runner, "Data Analyst, Bangalore")
    assert interrupts == []
    brief = done["brief"]
    MarketBrief.model_validate({k: v for k, v in brief.items() if k != "market_detail"})
    assert brief["run_notes"]["questions_and_answers"] == []
    assert brief["run_notes"]["postings_relevant"] >= 30
    assert brief["hiring_outlook"]["rating"] in ("Favourable", "Competitive", "Hard to fill")
    assert {c["country"] for c in fake_jobs.calls} == {"in"}  # model asked for "zz"; the tools node enforced the plan
    assert "Nope" not in brief["recommendations"]["lead_skills"]   # writer cannot invent skills
    # Postgres/PostgreSQL merged into one skill
    skills = [s["skill"] for s in brief["market_detail"]["skills"]["top"]]
    assert "PostgreSQL" in skills and "Postgres" not in skills
    assert "# Talent market brief" in done["markdown"]


def test_ambiguous_request_pauses_and_resumes(runner):
    done, interrupts = run_to_end(runner, "Engineer, Texas",
                                  answers=[{"answers": {"q1": "Software", "q2": "Austin"}}])
    assert len(interrupts) == 1 and interrupts[0]["type"] == "clarify"
    assert len(interrupts[0]["questions"]) == 2
    qa = done["brief"]["run_notes"]["questions_and_answers"]
    assert [q["answer"] for q in qa] == ["Software", "Austin"]
    assert done["brief"]["role"] == "Software Engineer"


def test_vague_answers_stop_after_two_rounds(runner):
    done, interrupts = run_to_end(runner, "Engineer, Texas", answers=["whatever", "whatever"])
    assert len(interrupts) == 2  # asked twice, then assumed
    notes = done["brief"]["run_notes"]
    assert any("Assumed" in a for a in notes["assumptions"])
    assert done["brief"]["run_notes"]["shortfall"]  # no role could be determined -> no search


def test_too_few_postings_broadens_twice_then_continues(fake_llm):
    from langgraph.store.memory import InMemoryStore
    from scout.runner import ScoutRunner
    jobs_api.set_client(FakeJobs(per_query=4))
    try:
        r = ScoutRunner(store=InMemoryStore())
        done, _ = run_to_end(r, "Data Analyst, Bangalore")
    finally:
        jobs_api.set_client(None)
    notes = done["brief"]["run_notes"]
    assert [x["round"] for x in notes["search_rounds"]] == [0, 1, 2]
    assert notes["shortfall"] is True
    assert any("broadened" in a for a in notes["assumptions"])


def test_api_errors_do_not_crash(fake_llm):
    from langgraph.store.memory import InMemoryStore
    from scout.runner import ScoutRunner
    jobs_api.set_client(FakeJobs(fail_kind="rate_limited"))
    try:
        done, _ = run_to_end(ScoutRunner(store=InMemoryStore()), "Data Analyst, Bangalore")
    finally:
        jobs_api.set_client(None)
    notes = done["brief"]["run_notes"]
    assert notes["postings_analysed"] == 0
    assert any("rate_limited" in w for w in notes["warnings"])
    assert done["brief"]["recommendations"]["salary_band"] is None


def test_large_volume_is_batched(runner, fake_jobs):
    fake_jobs.per_query = 150
    done, _ = run_to_end(runner, "Data Analyst, Bangalore", ctx=RunContext(batch_size=40))
    notes = done["brief"]["run_notes"]
    assert notes["postings_analysed"] > 200
    assert notes["analysis_batches"] == -(-notes["postings_analysed"] // 40)


def test_failed_extraction_is_reported(runner, fake_llm):
    fake_llm.fail_extraction = True
    done, _ = run_to_end(runner, "Data Analyst, Bangalore")
    notes = done["brief"]["run_notes"]
    assert any("batch" in w.lower() and "failed" in w.lower() for w in notes["warnings"])
    assert done["brief"]["recommendations"]["salary_band"] is not None  # pay does not need the LLM


def test_hallucinated_number_is_caught(runner, fake_llm):
    fake_llm.hallucinate_once = True
    done, _ = run_to_end(runner, "Data Analyst, Bangalore")
    assert fake_llm.writer_calls == 2          # retried with the violation listed
    assert "4321987" not in done["brief"]["summary"]


def test_plan_review_edit_then_approve(runner, fake_jobs):
    done, interrupts = run_to_end(runner, "Data Analyst, Bangalore", ctx=RunContext(review_plan=True),
                                  answers=[{"action": "edit", "plan": {"max_days_old": 14}}, "approve"])
    assert [i["type"] for i in interrupts] == ["review_plan", "review_plan"]
    assert interrupts[1]["plan"]["max_days_old"] == 14
    assert all(c["max_days_old"] == 14 for c in fake_jobs.calls)


def test_memory_remembers_currency(runner):
    run_to_end(runner, "Data Analyst, Bangalore in USD", user="alice")
    done, _ = run_to_end(runner, "Data Analyst, Mumbai", user="alice")
    assert done["brief"]["recommendations"]["salary_band"]["currency"] == "USD"
    assert any("saved currency" in a for a in done["brief"]["run_notes"]["assumptions"])


def test_unsupported_country(runner):
    done, interrupts = run_to_end(runner, "Diver, Atlantis", answers=["Atlantis", "Atlantis"])
    assert len(interrupts) == 2
    assert done["brief"]["run_notes"]["postings_analysed"] == 0
