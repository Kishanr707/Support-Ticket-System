from typing import List, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.auth.deps import require_role
from src.auth.routes import UserOut
from src.db.database import get_db
from src.db.models import User

router = APIRouter(prefix="/admin", tags=["admin"])


class RoleUpdate(BaseModel):
    role: Literal["user", "agent", "admin"]


@router.get("/users", response_model=List[UserOut])
def list_users(
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("admin")),
):
    """List all users. Admins only."""
    return db.query(User).order_by(User.id).all()


@router.patch("/users/{user_id}/role", response_model=UserOut)
def set_user_role(
    user_id: int,
    body: RoleUpdate,
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("admin")),
):
    """Change a user's role. Admins only."""
    # Stops the last admin from demoting themselves and locking everyone out.
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="You can't change your own role")

    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    user.role = body.role
    db.commit()
    db.refresh(user)
    return user