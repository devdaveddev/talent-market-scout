import json

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore


def _events(resp):
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]


def test_web_pause_and_resume(fake_llm, fake_jobs, monkeypatch):
    import web.app as webapp
    from scout.runner import ScoutRunner
    monkeypatch.setattr(webapp, "runner", ScoutRunner(store=InMemoryStore()))
    monkeypatch.setattr(webapp, "ACCESS_CODE", "")  # a local .env may set one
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


def test_access_code_gates_runs(fake_llm, fake_jobs, monkeypatch):
    import web.app as webapp
    from scout.runner import ScoutRunner
    monkeypatch.setattr(webapp, "runner", ScoutRunner(store=InMemoryStore()))
    monkeypatch.setattr(webapp, "ACCESS_CODE", "letmein")
    client = TestClient(webapp.app)

    assert client.get("/api/access").json() == {"required": True}
    assert client.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).status_code == 401
    assert client.post("/api/runs", json={"request": "Data Analyst, Bangalore"},
                       headers={"X-Access-Code": "wrong"}).status_code == 401
    assert client.post("/api/runs/abc/resume", json={"value": "x"}).status_code == 401
    ok = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"}, headers={"X-Access-Code": "letmein"})
    assert ok.status_code == 200 and _events(ok)[-1]["type"] == "done"
    assert client.get("/healthz").status_code == 200      # health check stays open for Render
