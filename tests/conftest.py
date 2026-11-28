import pytest

from src.api.main import app
from src.auth.deps import get_current_user
from src.db.models import User


@pytest.fixture(autouse=True)
def fake_admin():
    """Log every test in as an admin, unless a test overrides it."""
    app.dependency_overrides[get_current_user] = lambda: User(
        id=1, name="Test Admin", email="test_admin@example.com", role="admin"
    )
    yield
    app.dependency_overrides.pop(get_current_user, None)