from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_allowed_origin_gets_cors_header():
    r = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_unknown_origin_gets_no_cors_header():
    r = client.get("/health", headers={"Origin": "http://evil.example.com"})
    assert "access-control-allow-origin" not in r.headers