import json

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore


def _events(resp):
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]


def test_web_pause_and_resume(fake_llm, fake_jobs, monkeypatch):
    import web.app as webapp
    from scout.runner import ScoutRunner
    monkeypatch.setattr(webapp, "runner", ScoutRunner(store=InMemoryStore()))
    client = TestClient(webapp.app)

    evs = _events(client.post("/api/runs", json={"request": "Engineer, Texas", "user_id": "w"}))
    assert evs[0]["type"] == "started" and evs[-1]["type"] == "interrupt"
    thread = evs[0]["thread_id"]

    evs = _events(client.post(f"/api/runs/{thread}/resume", json={"value": {"answers": {"q1": "Software", "q2": "Austin"}}}))
    assert evs[-1]["type"] == "done"
    assert evs[-1]["brief"]["run_notes"]["questions_and_answers"][0]["answer"] == "Software"
    assert client.get("/api/prefs/w").json()["last_country"] == "us"
    assert "intake" in client.get("/api/graph").text
    assert client.get("/").status_code == 200
