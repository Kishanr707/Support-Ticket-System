from typing import List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.auth.deps import require_role
from src.db.database import get_db
from src.db.models import User

router = APIRouter(prefix="/users", tags=["users"])


class DirectoryUser(BaseModel):
    id: int
    name: str
    role: str
    email: Optional[str] = None  # only filled in for admins


class DirectoryOut(BaseModel):
    admins: List[DirectoryUser]
    agents: List[DirectoryUser]
    users: List[DirectoryUser]


@router.get("/directory", response_model=DirectoryOut)
def user_directory(
    db: Session = Depends(get_db),
    viewer: User = Depends(require_role("agent", "admin")),
):
    """Everyone, grouped by role. Agents and admins only.
    Emails are visible to admins only."""
    show_email = viewer.role == "admin"

    def group(role: str) -> List[DirectoryUser]:
        rows = db.query(User).filter(User.role == role).order_by(User.name).all()
        return [
            DirectoryUser(
                id=u.id,
                name=u.name,
                role=u.role,
                email=u.email if show_email else None,
            )
            for u in rows
        ]

    return DirectoryOut(admins=group("admin"), agents=group("agent"), users=group("user"))