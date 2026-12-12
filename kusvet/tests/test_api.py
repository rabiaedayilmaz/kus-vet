import pytest
from fastapi.testclient import TestClient

import app as appmod
from kusvet import rag
from kusvet.http import UpstreamError
from kusvet.ratelimit import SlidingWindow

OK = {"answer": "x", "answered": True, "sources": [], "emergency": False,
      "emergency_message": None, "disclaimer": "d", "cached": False}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(rag, "ask", lambda q, lang="tr": OK)
    monkeypatch.setattr(appmod, "per_min", SlidingWindow(3, 60))
    monkeypatch.setattr(appmod, "global_min", SlidingWindow(1000, 60))
    return TestClient(appmod.app)


def test_home_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and "KuşVet" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-frame-options"] == "DENY"
    assert client.get("/static/app.js").status_code == 200


def test_ask_ok_and_legacy_route(client):
    assert client.post("/api/ask", json={"question": "Kuşum hasta mı?"}).json() == OK
    assert client.post("/ask", json={"question": "Kuşum hasta mı?"}).status_code == 200


def test_validation(client):
    r = client.post("/api/ask", json={"question": "a"})
    assert r.status_code == 422 and "karakter" in r.json()["error"]
    assert client.post("/api/ask", json={"question": "x" * 5000}).status_code == 422


def test_rate_limit_per_ip(client):
    h = {"X-Forwarded-For": "1.2.3.4"}
    codes = [client.post("/api/ask", json={"question": "soru 1"}, headers=h).status_code
             for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    # başka IP etkilenmez
    assert client.post("/api/ask", json={"question": "soru 1"},
                       headers={"X-Forwarded-For": "5.6.7.8"}).status_code == 200


def test_upstream_error_is_503(client, monkeypatch):
    def boom(q, lang="tr"):
        raise UpstreamError("gemini", 500, "secret-ish detail")
    monkeypatch.setattr(rag, "ask", boom)
    r = client.post("/api/ask", json={"question": "Kuşum hasta mı?"})
    assert r.status_code == 503 and "secret" not in r.text


def test_docs_disabled(client):
    assert client.get("/docs").status_code == 404


def test_lang_is_passed_and_errors_localized(client, monkeypatch):
    seen = []
    monkeypatch.setattr(rag, "ask", lambda q, lang="tr": seen.append(lang) or OK)
    assert client.post("/api/ask", json={"question": "Is Teflon toxic?", "lang": "en"}).status_code == 200
    assert client.post("/api/ask", json={"question": "Teflon zararlı mı?"}).status_code == 200
    assert seen == ["en", "tr"]
    r = client.post("/api/ask", json={"question": "x"}, headers={"X-Lang": "en"})
    assert r.status_code == 422 and r.json()["error"].startswith("The question must be")
    r = client.post("/api/ask", json={"question": "x"})
    assert r.json()["error"].startswith("Soru 3 ile")
    assert client.post("/api/ask", json={"question": "hello?", "lang": "de"}).status_code == 422
