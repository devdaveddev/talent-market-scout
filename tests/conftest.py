import pytest
from langgraph.store.memory import InMemoryStore

from scout import jobs_api
from scout.nodes import analysis, brief, intake, planning, sourcing
from scout.runner import ScoutRunner

from .fakes import FakeJobs, FakeLLM


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM()
    for mod in (intake, planning, analysis, brief):
        monkeypatch.setattr(mod, "structured", llm.structured)
    monkeypatch.setattr(sourcing, "chat_model", llm.chat_model)
    return llm


@pytest.fixture
def fake_jobs():
    jobs = FakeJobs()
    jobs_api.set_client(jobs)
    yield jobs
    jobs_api.set_client(None)


@pytest.fixture
def runner(fake_llm, fake_jobs):
    return ScoutRunner(store=InMemoryStore())


def run_to_end(runner, request, ctx=None, answers=(), user="u1"):
    """Run a request, answering pauses from `answers` in order. Returns (done_event, interrupts)."""
    answers = list(answers)
    thread, events = runner.start(request, user, ctx)
    interrupts = []
    while True:
        last = None
        for ev in events:
            last = ev
            if ev["type"] == "interrupt":
                break
        if last["type"] == "interrupt":
            interrupts.append(last["payload"])
            events = runner.resume(thread, answers.pop(0))
            continue
        return last, interrupts
