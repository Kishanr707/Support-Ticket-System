import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.main import app
from src.db.database import get_db

client = TestClient(app)


class BrokenSession:
    def execute(self, *args, **kwargs):
        raise RuntimeError("database is down")

    def close(self):
        pass


@pytest.fixture
def working_db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Session = sessionmaker(bind=engine)

    def override():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    yield
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def broken_db():
    def override():
        yield BrokenSession()

    app.dependency_overrides[get_db] = override
    yield
    app.dependency_overrides.pop(get_db, None)


def test_ready_returns_200_when_database_works(working_db):
    r = client.get("/health/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready"}


def test_ready_returns_503_when_database_fails(broken_db):
    r = client.get("/health/ready")
    assert r.status_code == 503