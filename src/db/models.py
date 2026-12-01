"""
src/db/models.py

Database model for support tickets.

Every prediction made through /predict is logged here.
Human-confirmed corrections are stored separately and should be used
for future retraining.
"""

from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint

from src.db.database import Base


class Ticket(Base):
    __tablename__ = "tickets"

    id = Column(Integer, primary_key=True, index=True)
    ticket_text = Column(Text, nullable=False)
    # Who submitted the ticket. Nullable so tickets created before this
    # change (which have no owner) stay valid.
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
        # The agent/admin responsible for this ticket (NULL = unassigned).
    assigned_to = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
        # Client-supplied key that makes a submission safe to retry.
    idempotency_key = Column(String(64), nullable=True)
        # Optimistic locking: incremented automatically on every update.
    version = Column(Integer, nullable=False, default=1, server_default="1")
        # Soft delete: NULL = live ticket.
    deleted_at = Column(DateTime, nullable=True)
    deleted_by = Column(String(100), nullable=True)

    # ML prediction
    predicted_priority = Column(String(20), nullable=False)
    confidence = Column(Float, nullable=False)
    needs_human_review = Column(Boolean, nullable=False, default=False)

    # Human feedback
    # NULL means the ticket has not been reviewed yet.
    confirmed_priority = Column(String(20), nullable=True)
    corrected_by = Column(String(100), nullable=True)
    corrected_at = Column(DateTime, nullable=True)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
    )

    __table_args__ = (
        UniqueConstraint("user_id", "idempotency_key", name="uq_tickets_user_idempotency"),
    )

    __mapper_args__ = {"version_id_col": version}

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    # "user", "agent" or "admin"
    role = Column(String(20), nullable=False, default="user")
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )