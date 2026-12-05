from fastapi.testclient import TestClient

from jobpilot.api import create_app
from jobpilot.config import Settings
from jobpilot.llm import MockLLM
from jobpilot.synth import generate_jobs


def make_client(tmp_path):
    app = create_app(Settings(db_path=str(tmp_path / "t.db")), llm=MockLLM())
    c = TestClient(app)
    r = c.post("/jobs/ingest", json=[j.model_dump(mode="json") for j in generate_jobs(100, seed=5)])
    assert r.status_code == 200 and r.json()["upserted"]["inserted"] == 100
    return c


def test_health_search_chat_flow(tmp_path):
    c = make_client(tmp_path)
    assert c.get("/health").json()["indexed"] == 100
    res = c.get("/search", params={"q": "llm engineer", "k": 3, "mode": "bm25"}).json()
    assert len(res) == 3 and "breakdown" in res[0]
    r = c.post("/chat", json={"user_id": "a", "message": "I know python and rag, find LLM jobs"}).json()
    assert r["job_ids"] and r["trace"][0]["tool"] == "update_profile"
    assert "python" in c.get("/users/a/profile").json()["skills"]


def test_reingest_unchanged_does_not_reembed_and_expire(tmp_path):
    c = make_client(tmp_path)
    again = c.post("/jobs/ingest", json=[j.model_dump(mode="json") for j in generate_jobs(100, seed=5)]).json()
    assert again["upserted"]["unchanged"] == 100 and again["index"]["embedded"] == 0
    assert c.post("/jobs/job-0001/expire").status_code == 200
    assert c.post("/jobs/nope/expire").status_code == 404


def test_validation_errors(tmp_path):
    c = make_client(tmp_path)
    assert c.post("/chat", json={"user_id": "a", "message": ""}).status_code == 422
    assert c.post("/feedback", json={"user_id": "a", "job_id": "zzz", "label": "like"}).status_code == 404
