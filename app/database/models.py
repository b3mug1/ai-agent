"""
database/models.py — SQLAlchemy ORM Models
============================================

These models define the PostgreSQL schema for persistent data.

Tables:
  - sessions:       Stores completed agent session summaries.
  - memory_entries: Stores long-term memory snippets (key facts, learnings).
  - tool_calls:     Audit log of every tool call (for debugging + analytics).

We use SQLAlchemy 2.0 async style with:
  - `DeclarativeBase` (modern replacement for the old `Base = declarative_base()`)
  - `Mapped[type]` annotations (type-safe column definitions)
  - `mapped_column()` (replaces `Column()`)

The async engine and session factory are set up in database/repository.py.
"""

from datetime import datetime, UTC
from uuid import uuid4

from sqlalchemy import String, Text, Integer, Float, Boolean, DateTime, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """
    Base class for all ORM models.

    All models inherit from this. SQLAlchemy uses it to track which tables
    belong to this application when running migrations.
    """
    pass


class Session(Base):
    """
    A completed agent session.

    Stored after every run for:
      - Audit / observability
      - Long-term memory retrieval
      - Usage analytics

    Distinct from the in-memory AgentSession Pydantic model —
    that's the running state, this is the persisted record.
    """
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    user_message: Mapped[str] = mapped_column(Text, nullable=False)
    final_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    iterations: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )

    # Relationship: one session → many tool call records.
    tool_calls: Mapped[list["ToolCallRecord"]] = relationship(
        "ToolCallRecord", back_populates="session", cascade="all, delete-orphan"
    )


class MemoryEntry(Base):
    """
    A single long-term memory snippet.

    When the agent completes a session, important facts are extracted and
    stored here. Future sessions can query these entries for relevant context.

    Future improvement: add a `embedding` column (pgvector) for semantic search.
    """
    __tablename__ = "memory_entries"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    # The fact or summary to remember.
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # Keywords for simple text search (space-separated).
    keywords: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Which session produced this memory.
    session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


class ToolCallRecord(Base):
    """
    Audit log of tool calls.

    Useful for:
      - Debugging: what did the agent actually call?
      - Analytics: which tools are used most?
      - Security: was a dangerous tool called?
    """
    __tablename__ = "tool_calls"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.id"), nullable=False
    )
    tool_name: Mapped[str] = mapped_column(String(100), nullable=False)
    arguments: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON string
    result: Mapped[str | None] = mapped_column(Text, nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    called_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )

    # Relationship back to session.
    session: Mapped["Session"] = relationship("Session", back_populates="tool_calls")
