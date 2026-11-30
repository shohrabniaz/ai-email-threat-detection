from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src import api


@pytest.fixture
def client(model_path, monkeypatch) -> TestClient:
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    api.get_classifier.cache_clear()
    app = api.create_app()
    yield TestClient(app)
    api.get_classifier.cache_clear()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_categories(client):
    r = client.get("/api/categories")
    assert r.status_code == 200
    assert set(r.json()["categories"]) == {
        "legitimate", "phishing", "bec", "spam", "scam", "malicious"
    }


def test_classify_json_valid(client):
    r = client.post(
        "/api/classify",
        json={
            "sender": "security@micr0soft-account.com",
            "subject": "Verify your account now",
            "body": "Confirm your password within 24 hours: http://micr0soft-account.com/verify",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["category"] in {"phishing", "malicious", "scam"}
    assert 0 <= body["confidence"] <= 1
    assert body["reasons"]


def test_classify_json_requires_content(client):
    r = client.post("/api/classify", json={"sender": "a@b.com"})
    assert r.status_code == 422


def test_classify_json_oversize_subject(client):
    r = client.post("/api/classify", json={"subject": "x" * 3000, "body": "y"})
    assert r.status_code == 422  # exceeds max_length


def test_classify_eml_endpoint(client, samples_dir):
    raw = (samples_dir / "bec_example.eml").read_text(encoding="utf-8")
    r = client.post("/api/classify-eml", content=raw, headers={"Content-Type": "text/plain"})
    assert r.status_code == 200
    assert r.json()["category"] in {"bec", "phishing", "scam"}


def test_classify_eml_empty(client):
    r = client.post("/api/classify-eml", content="   ", headers={"Content-Type": "text/plain"})
    assert r.status_code == 422


def test_dashboard_get(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "SOC" in r.text


def test_dashboard_post(client):
    r = client.post("/classify", data={"subject": "Hello", "body": "Routine status update, thanks."})
    assert r.status_code == 200
    assert "Confidence" in r.text


def test_dashboard_post_empty_shows_error(client):
    r = client.post("/classify", data={"subject": "", "body": ""})
    assert r.status_code == 200
    assert "provide a subject or body" in r.text


def test_model_not_loaded_returns_503(model_path, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    api.get_classifier.cache_clear()
    app = api.create_app()
    c = TestClient(app)
    r = c.post("/api/classify", json={"subject": "hi", "body": "there"})
    assert r.status_code == 503
    api.get_classifier.cache_clear()
