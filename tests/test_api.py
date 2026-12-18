"""API tests for PakLaw RAG (uses the real index via TestClient)."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["index_built"] is True
    assert body["chunks"] > 300


def test_ask_endpoint():
    r = client.post("/ask", json={"question": "What is the national language of Pakistan?"})
    assert r.status_code == 200
    body = r.json()
    assert "251" in body["citations"]
    assert body["answer"]
    assert body["chunks"]


def test_ask_rejects_short_question():
    r = client.post("/ask", json={"question": "hi"})
    assert r.status_code == 422
