import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.auth.deps import get_current_user
from src.db.models import User

client = TestClient(app)

BODY = {"confirmed_priority": "Low"}

AGENT_ONLY = [
    ("get", "/tickets", None),
    ("get", "/tickets/review", None),
    ("post", "/tickets/1/correct", BODY),
]


def _login_as(role: str):
    app.dependency_overrides[get_current_user] = lambda: User(
        id=2, name="Tester", email="tester@example.com", role=role
    )


def _logged_out():
    app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.parametrize("method,path,body", AGENT_ONLY)
def test_no_token_returns_401(method, path, body):
    _logged_out()
    assert client.request(method, path, json=body).status_code == 401


def test_predict_without_token_returns_401():
    _logged_out()
    response = client.post("/predict", json={"ticket_text": "vpn down"})
    assert response.status_code == 401


@pytest.mark.parametrize("method,path,body", AGENT_ONLY)
def test_normal_user_gets_403(method, path, body):
    _login_as("user")
    assert client.request(method, path, json=body).status_code == 403

ADMIN_ONLY = [
    ("get", "/admin/users", None),
    ("patch", "/admin/users/1/role", {"role": "agent"}),
]


@pytest.mark.parametrize("method,path,body", ADMIN_ONLY)
def test_admin_routes_no_token_returns_401(method, path, body):
    _logged_out()
    assert client.request(method, path, json=body).status_code == 401


@pytest.mark.parametrize("role", ["user", "agent"])
@pytest.mark.parametrize("method,path,body", ADMIN_ONLY)
def test_admin_routes_reject_non_admins(role, method, path, body):
    _login_as(role)
    assert client.request(method, path, json=body).status_code == 403

@pytest.mark.parametrize("role", ["user", "agent"])
def test_assign_rejects_non_admins(role):
    _login_as(role)
    response = client.patch("/tickets/1/assign", json={"agent_id": 1})
    assert response.status_code == 403

def test_directory_no_token_returns_401():
    _logged_out()
    assert client.get("/users/directory").status_code == 401


def test_directory_rejects_plain_users():
    _login_as("user")
    assert client.get("/users/directory").status_code == 403