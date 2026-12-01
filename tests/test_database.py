"""tests/test_database.py — unit tests for the DB-backed API endpoints

Uses an in-memory SQLite database, overriding the get_db dependency, so
these tests never touch the real tickets.db file.
"""
from src.auth.deps import get_current_user
from src.db.models import User
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from src.auth.deps import get_current_user
from src.db.models import User
from src.api.main import app
from src.db.database import Base, get_db


# In-memory SQLite, shared across the whole test module.
#
# StaticPool is required because SQLite's ":memory:" database is normally
# created separately for each connection. StaticPool forces all sessions
# to reuse the same connection.
engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def fresh_db():
    """Use the in-memory DB and create fresh tables for every test."""
    app.dependency_overrides[get_db] = override_get_db
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    """Use a small fake ML model so tests do not depend on the real model."""
    X = [
        "vpn is down",
        "password reset needed",
        "printer out of paper",
    ]

    y = [
        "High",
        "Medium",
        "Low",
    ]

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(X, y)

    monkeypatch.setattr(
        "src.model.predict.load_model",
        lambda model_path=None: pipeline,
    )


client = TestClient(app)


def test_predict_logs_a_ticket():
    """Prediction should return priority, confidence, review status and ticket ID."""
    response = client.post(
        "/predict",
        json={"ticket_text": "the vpn is down"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["priority"] in {
        "Blocker",
        "Highest",
        "High",
        "Medium",
        "Low",
    }

    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["needs_human_review"], bool)
    assert isinstance(data["ticket_id"], int)

    assert "priority" in data
    assert "ticket_id" in data


def test_predicted_ticket_appears_in_list():
    """A predicted ticket should be stored and returned by GET /tickets."""
    response = client.post(
        "/predict",
        json={"ticket_text": "printer out of paper"},
    )

    assert response.status_code == 200

    response = client.get("/tickets")

    assert response.status_code == 200

    tickets = response.json()

    assert len(tickets) >= 1
    assert tickets[0]["confirmed_priority"] is None


def test_correct_ticket_updates_confirmed_priority():
    """An admin correction should update the confirmed priority."""
    predict_response = client.post(
        "/predict",
        json={"ticket_text": "password reset needed"},
    )

    assert predict_response.status_code == 200

    ticket_id = predict_response.json()["ticket_id"]

    correct_response = client.post(
        f"/tickets/{ticket_id}/correct",
        json={
            "confirmed_priority": "Highest"
        },
    )

    assert correct_response.status_code == 200

    data = correct_response.json()

    assert data["confirmed_priority"] == "Highest"
    assert data["corrected_by"] == "test_admin@example.com"
    assert data["corrected_at"] is not None


def test_correct_nonexistent_ticket_returns_404():
    """Correcting a ticket that does not exist should return 404."""
    response = client.post(
        "/tickets/999999/correct",
        json={"confirmed_priority": "Low"},
    )

    assert response.status_code == 404

def test_prediction_metadata_is_stored():
    """Confidence and human-review status should be persisted."""
    response = client.post(
        "/predict",
        json={"ticket_text": "the vpn is down"},
    )

    assert response.status_code == 200

    prediction = response.json()

    response = client.get("/tickets")

    assert response.status_code == 200

    tickets = response.json()

    ticket = next(
    ticket for ticket in tickets
    if ticket["id"] == prediction["ticket_id"]
    )

    assert ticket["confidence"] is not None
    assert "needs_human_review" in ticket

    ticket = tickets[0]

    assert ticket["id"] == prediction["ticket_id"]
    assert ticket["confidence"] == prediction["confidence"]
    assert ticket["needs_human_review"] == prediction["needs_human_review"]


def test_admin_can_promote_user():
    db = TestingSessionLocal()
    target = User(name="T", email="t@example.com", password_hash="x", role="user")
    db.add(target)
    db.commit()
    db.refresh(target)
    target_id = target.id
    db.close()

    app.dependency_overrides[get_current_user] = lambda: User(
        id=999, name="A", email="a@example.com", role="admin"
    )
    response = client.patch(f"/admin/users/{target_id}/role", json={"role": "agent"})

    assert response.status_code == 200
    assert response.json()["role"] == "agent"


def test_admin_cannot_change_own_role():
    app.dependency_overrides[get_current_user] = lambda: User(
        id=999, name="A", email="a@example.com", role="admin"
    )
    response = client.patch("/admin/users/999/role", json={"role": "user"})
    assert response.status_code == 400



def _login_as(user_id: int):
    app.dependency_overrides[get_current_user] = lambda: User(
        id=user_id, name="Tester", email=f"t{user_id}@example.com", role="user"
    )


def test_mine_returns_only_own_tickets():
    """Users see their own tickets and nobody else's."""
    _login_as(1)
    client.post("/predict", json={"ticket_text": "the vpn is down"})

    assert len(client.get("/tickets/mine").json()) == 1

    _login_as(2)
    assert client.get("/tickets/mine").json() == []

def test_admin_can_assign_ticket_to_agent():
    db = TestingSessionLocal()
    agent = User(name="Ag", email="ag@example.com", password_hash="x", role="agent")
    db.add(agent)
    db.commit()
    db.refresh(agent)
    agent_id = agent.id
    db.close()

    ticket_id = client.post("/predict", json={"ticket_text": "the vpn is down"}).json()["ticket_id"]

    app.dependency_overrides[get_current_user] = lambda: User(
        id=999, name="A", email="a@example.com", role="admin"
    )
    response = client.patch(f"/tickets/{ticket_id}/assign", json={"agent_id": agent_id})

    assert response.status_code == 200
    assert response.json()["assigned_to"] == agent_id


def test_cannot_assign_ticket_to_normal_user():
    db = TestingSessionLocal()
    plain = User(name="P", email="p@example.com", password_hash="x", role="user")
    db.add(plain)
    db.commit()
    db.refresh(plain)
    plain_id = plain.id
    db.close()

    ticket_id = client.post("/predict", json={"ticket_text": "the vpn is down"}).json()["ticket_id"]

    app.dependency_overrides[get_current_user] = lambda: User(
        id=999, name="A", email="a@example.com", role="admin"
    )
    response = client.patch(f"/tickets/{ticket_id}/assign", json={"agent_id": plain_id})

    assert response.status_code == 400

def test_same_idempotency_key_creates_one_ticket():
    """A retried submission returns the original ticket, not a duplicate."""
    headers = {"Idempotency-Key": "abc-123"}
    first = client.post("/predict", json={"ticket_text": "the vpn is down"}, headers=headers)
    second = client.post("/predict", json={"ticket_text": "the vpn is down"}, headers=headers)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["ticket_id"] == second.json()["ticket_id"]
    assert len(client.get("/tickets").json()) == 1


def test_different_idempotency_keys_create_separate_tickets():
    first = client.post("/predict", json={"ticket_text": "the vpn is down"},
                        headers={"Idempotency-Key": "key-1"})
    second = client.post("/predict", json={"ticket_text": "the vpn is down"},
                         headers={"Idempotency-Key": "key-2"})

    assert first.json()["ticket_id"] != second.json()["ticket_id"]


def test_no_idempotency_key_still_creates_separate_tickets():
    first = client.post("/predict", json={"ticket_text": "the vpn is down"})
    second = client.post("/predict", json={"ticket_text": "the vpn is down"})

    assert first.json()["ticket_id"] != second.json()["ticket_id"]

def test_stale_version_is_rejected_with_409():
    """Two edits based on the same version: the second must be rejected."""
    ticket_id = client.post("/predict", json={"ticket_text": "the vpn is down"}).json()["ticket_id"]
    assert client.get("/tickets").json()[0]["version"] == 1

    first = client.post(
        f"/tickets/{ticket_id}/correct",
        json={"confirmed_priority": "High", "version": 1},
    )
    assert first.status_code == 200
    assert first.json()["version"] == 2

    second = client.post(
        f"/tickets/{ticket_id}/correct",
        json={"confirmed_priority": "Low", "version": 1},
    )
    assert second.status_code == 409
    # the first edit was not overwritten
    assert client.get("/tickets").json()[0]["confirmed_priority"] == "High"


def test_stale_version_blocks_assignment_too():
    ticket_id = client.post("/predict", json={"ticket_text": "the vpn is down"}).json()["ticket_id"]
    client.post(
        f"/tickets/{ticket_id}/correct",
        json={"confirmed_priority": "High", "version": 1},
    )

    response = client.patch(
        f"/tickets/{ticket_id}/assign",
        json={"agent_id": 1, "version": 1},
    )
    assert response.status_code == 409

def test_corrected_by_cannot_be_spoofed():
    """The client can't choose who the correction is attributed to."""
    ticket_id = client.post("/predict", json={"ticket_text": "the vpn is down"}).json()["ticket_id"]

    response = client.post(
        f"/tickets/{ticket_id}/correct",
        json={"confirmed_priority": "High", "corrected_by": "someone_else@example.com"},
    )

    assert response.status_code == 200
    assert response.json()["corrected_by"] == "test_admin@example.com"

<<<<<<< HEAD
def _make_ticket() -> int:
    return client.post("/predict", json={"ticket_text": "the vpn is down"}).json()["ticket_id"]


def test_admin_delete_hides_ticket_everywhere():
    ticket_id = _make_ticket()

    assert client.delete(f"/tickets/{ticket_id}").status_code == 204

    assert client.get("/tickets").json() == []
    response = client.post(f"/tickets/{ticket_id}/correct", json={"confirmed_priority": "High"})
    assert response.status_code == 404
    assert client.delete(f"/tickets/{ticket_id}").status_code == 404


def test_owner_can_delete_untouched_ticket():
    ticket_id = _make_ticket()  # created by user id 1
    _login_as(1)                # now acting as a normal user with id 1

    assert client.delete(f"/tickets/{ticket_id}").status_code == 204
    assert client.get("/tickets/mine").json() == []


def test_user_cannot_delete_someone_elses_ticket():
    ticket_id = _make_ticket()
    _login_as(2)

    assert client.delete(f"/tickets/{ticket_id}").status_code == 404


def test_owner_cannot_delete_after_review():
    ticket_id = _make_ticket()
    client.post(f"/tickets/{ticket_id}/correct", json={"confirmed_priority": "High"})  # as admin
    _login_as(1)

    assert client.delete(f"/tickets/{ticket_id}").status_code == 403


def test_delete_with_stale_version_returns_409():
    ticket_id = _make_ticket()

    assert client.delete(f"/tickets/{ticket_id}?version=99").status_code == 409
=======
def _add_users():
    db = TestingSessionLocal()
    db.add_all([
        User(name="Ann", email="ann@example.com", password_hash="x", role="admin"),
        User(name="Bo", email="bo@example.com", password_hash="x", role="agent"),
        User(name="Cy", email="cy@example.com", password_hash="x", role="user"),
    ])
    db.commit()
    db.close()


def test_directory_groups_users_by_role_and_admin_sees_emails():
    _add_users()  # the default test login is an admin

    data = client.get("/users/directory").json()

    assert [u["name"] for u in data["admins"]] == ["Ann"]
    assert [u["name"] for u in data["agents"]] == ["Bo"]
    assert [u["name"] for u in data["users"]] == ["Cy"]
    assert data["admins"][0]["email"] == "ann@example.com"


def test_directory_hides_emails_from_agents():
    _add_users()
    app.dependency_overrides[get_current_user] = lambda: User(
        id=999, name="Ag", email="ag@example.com", role="agent"
    )

    data = client.get("/users/directory").json()

    assert all(u["email"] is None for group in data.values() for u in group)
    assert len(data["users"]) == 1
>>>>>>> 36616c2c (Add read-only user directory grouped by role)
