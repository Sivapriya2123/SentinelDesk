import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402


class FakePipeline:
    def run(self, subject, body):
        return {"tier": "REUSE", "subject": subject, "body": body}


api.app.dependency_overrides[api.get_pipeline] = lambda: FakePipeline()
client = TestClient(api.app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_triage_returns_pipeline_output():
    r = client.post("/triage", json={"subject": "Login", "body": "Cannot sign in"})
    assert r.status_code == 200 and r.json()["tier"] == "REUSE"


def test_empty_body_is_rejected():
    assert client.post("/triage", json={"subject": "x", "body": ""}).status_code == 422
