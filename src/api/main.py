"""
src/api/main.py

FastAPI wrapper around predict(), with database logging, role-based
access control, duplicate-submission protection, optimistic locking and
soft delete.

Access rules:
    /health                          public
    /health/ready                    public
    /auth/register, /auth/login      public
    /predict                         any logged-in user
    /tickets/mine                    any logged-in user
    DELETE /tickets/{id}             admin (any) or owner (untouched only)
    /tickets, /tickets/review        agent or admin
    /tickets/assigned                agent or admin
    /tickets/{id}/correct            agent or admin
    /tickets/{id}/assign             admin
    /admin/...                       admin

Run locally with:
    uvicorn src.api.main:app --reload

Then visit http://127.0.0.1:8000/docs for interactive API docs.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
import os
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from src.admin.routes import router as admin_router
from src.auth.deps import get_current_user, require_role
from src.auth.routes import router as auth_router

from src.admin.routes import router as admin_router
from src.users.routes import router as users_router

from src.db.database import get_db
from src.db.models import Ticket, User
from src.model.predict import needs_human_review, predict_with_confidence


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tables are created by Alembic migrations (alembic upgrade head),
    # not by create_all at startup.
    yield


app = FastAPI(
    title="Support Ticket Priority API",
    description="Predicts ticket priority (Blocker/Highest/High/Medium/Low) from ticket text.",
    version="0.4.0",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(users_router)

# CORS: a browser only lets the frontend call this API if its origin is
# listed here. Set CORS_ORIGINS (comma-separated) in each environment.
_cors_origins = [
    o.strip()
    for o in os.environ.get(
        "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "Idempotency-Key"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class TicketRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1, description="Raw ticket text")


class PredictionResponse(BaseModel):
    priority: str
    confidence: float
    needs_human_review: bool
    ticket_id: int


class TicketOut(BaseModel):
    id: int
    ticket_text: str
    user_id: Optional[int] = None
    assigned_to: Optional[int] = None
    version: int
    predicted_priority: str
    confidence: float
    needs_human_review: bool
    confirmed_priority: Optional[str] = None
    corrected_by: Optional[str] = None
    created_at: datetime
    corrected_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class CorrectionRequest(BaseModel):
    confirmed_priority: str = Field(
        ...,
        description="The human-confirmed correct priority",
    )
    version: Optional[int] = None  # the version the client last saw

    @field_validator("confirmed_priority")
    @classmethod
    def validate_priority(cls, value: str) -> str:
        allowed_priorities = {"Blocker", "Highest", "High", "Medium", "Low"}

        if value not in allowed_priorities:
            raise ValueError(
                "confirmed_priority must be one of: "
                "Blocker, Highest, High, Medium, Low"
            )

        return value


class AssignRequest(BaseModel):
    agent_id: Optional[int] = None  # None un-assigns the ticket
    version: Optional[int] = None  # the version the client last saw


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _live(db: Session):
    """Tickets that haven't been soft-deleted.

    NOTE: this is the only place (besides _find_by_key) that should call
    db.query(Ticket) directly. Everything else goes through _live().
    """
    return db.query(Ticket).filter(Ticket.deleted_at.is_(None))


def _prediction_from_ticket(ticket: Ticket) -> PredictionResponse:
    return PredictionResponse(
        priority=ticket.predicted_priority,
        confidence=ticket.confidence,
        needs_human_review=ticket.needs_human_review,
        ticket_id=ticket.id,
    )


def _find_by_key(db: Session, user_id: int, key: str) -> Optional[Ticket]:
    return (
        db.query(Ticket)
        .filter(Ticket.user_id == user_id, Ticket.idempotency_key == key)
        .first()
    )


def _check_version(ticket: Ticket, expected: Optional[int]) -> None:
    if expected is not None and ticket.version != expected:
        raise HTTPException(
            status_code=409,
            detail=f"Ticket was changed by someone else (now at version {ticket.version}). Reload and try again.",
        )


def _commit_or_conflict(db: Session) -> None:
    try:
        db.commit()
    except StaleDataError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Ticket was changed by someone else at the same moment. Reload and try again.",
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health():
    """Basic liveness check."""
    return {"status": "ok"}

@app.get("/health/ready")
def health_ready(db: Session = Depends(get_db)):
    """Readiness check: confirms the database answers. Returns 503 if not."""
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionResponse)
def predict_priority(
    request: TicketRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    idempotency_key: Optional[str] = Header(default=None, min_length=1, max_length=64),
):
    """Predict the priority of a ticket and log it. Requires a logged-in user.

    Send an `Idempotency-Key` header to make retries safe: repeating a
    request with the same key returns the original ticket instead of
    creating a second one.
    """
    # Fast path: this key was already used, so return the original ticket.
    if idempotency_key:
        existing = _find_by_key(db, user.id, idempotency_key)
        if existing:
            return _prediction_from_ticket(existing)

    try:
        priority, confidence = predict_with_confidence(request.ticket_text)
        review_required = needs_human_review(priority, confidence)
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Model file not found. Run `python -m src.model.train` first.",
        )

    ticket = Ticket(
        ticket_text=request.ticket_text,
        predicted_priority=priority,
        confidence=confidence,
        needs_human_review=review_required,
        user_id=user.id,
        idempotency_key=idempotency_key,
    )
    db.add(ticket)
    try:
        db.commit()
    except IntegrityError:
        # Two requests with the same key arrived at the same moment and
        # the other one won. The database constraint caught it, so return
        # the ticket that was created.
        db.rollback()
        if idempotency_key:
            existing = _find_by_key(db, user.id, idempotency_key)
            if existing:
                return _prediction_from_ticket(existing)
        raise
    db.refresh(ticket)

    return _prediction_from_ticket(ticket)


@app.get("/tickets", response_model=List[TicketOut])
def list_tickets(
    db: Session = Depends(get_db),
    user: User = Depends(require_role("agent", "admin")),
):
    """List all live tickets, most recent first. Agents and admins only."""
    return _live(db).order_by(Ticket.created_at.desc()).all()


@app.get("/tickets/review", response_model=List[TicketOut])
def list_tickets_for_review(
    db: Session = Depends(get_db),
    user: User = Depends(require_role("agent", "admin")),
):
    """List tickets that require human review and have not been corrected.
    Agents and admins only."""
    return (
        _live(db)
        .filter(
            Ticket.needs_human_review.is_(True),
            Ticket.confirmed_priority.is_(None),
        )
        .order_by(Ticket.created_at.desc())
        .all()
    )


@app.get("/tickets/mine", response_model=List[TicketOut])
def list_my_tickets(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """List the logged-in user's own tickets, most recent first."""
    return (
        _live(db)
        .filter(Ticket.user_id == user.id)
        .order_by(Ticket.created_at.desc())
        .all()
    )


@app.get("/tickets/assigned", response_model=List[TicketOut])
def list_assigned_tickets(
    db: Session = Depends(get_db),
    user: User = Depends(require_role("agent", "admin")),
):
    """Tickets assigned to the logged-in agent or admin."""
    return (
        _live(db)
        .filter(Ticket.assigned_to == user.id)
        .order_by(Ticket.created_at.desc())
        .all()
    )


@app.post("/tickets/{ticket_id}/correct", response_model=TicketOut)
def correct_ticket(
    ticket_id: int,
    correction: CorrectionRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_role("agent", "admin")),
):
    """Submit the human-confirmed correct priority for a ticket.
    Agents and admins only.

    This is the feedback-loop endpoint: any future retraining pipeline
    should train on confirmed_priority, never predicted_priority.
    The correction is attributed to the logged-in user, never to a name
    supplied by the client.
    """
    ticket = _live(db).filter(Ticket.id == ticket_id).first()
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    _check_version(ticket, correction.version)

    ticket.confirmed_priority = correction.confirmed_priority
    ticket.corrected_by = user.email[:100]
    ticket.corrected_at = datetime.now(timezone.utc)
    _commit_or_conflict(db)
    db.refresh(ticket)

    return ticket


@app.patch("/tickets/{ticket_id}/assign", response_model=TicketOut)
def assign_ticket(
    ticket_id: int,
    body: AssignRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("admin")),
):
    """Assign a ticket to an agent or admin, or unassign it. Admins only."""
    ticket = _live(db).filter(Ticket.id == ticket_id).first()
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    _check_version(ticket, body.version)

    if body.agent_id is not None:
        agent = db.query(User).filter(User.id == body.agent_id).first()
        if agent is None or agent.role not in ("agent", "admin"):
            raise HTTPException(
                status_code=400, detail="agent_id must be an existing agent or admin"
            )

    ticket.assigned_to = body.agent_id
    _commit_or_conflict(db)
    db.refresh(ticket)
    return ticket


@app.delete("/tickets/{ticket_id}", status_code=204)
def delete_ticket(
    ticket_id: int,
    version: Optional[int] = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Soft-delete a ticket. Admins can delete any ticket. Everyone else
    can delete only their own, and only before it is reviewed or assigned."""
    ticket = _live(db).filter(Ticket.id == ticket_id).first()
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")

    if user.role != "admin":
        if ticket.user_id != user.id:
            # 404, not 403, so people can't probe which ticket ids exist.
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
        if ticket.confirmed_priority is not None or ticket.assigned_to is not None:
            raise HTTPException(
                status_code=403,
                detail="This ticket is already being handled and can't be deleted. Ask an admin.",
            )

    _check_version(ticket, version)

    ticket.deleted_at = datetime.now(timezone.utc)
    ticket.deleted_by = user.email[:100]
    ticket.idempotency_key = None  # frees the key
    _commit_or_conflict(db)