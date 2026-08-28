"""
database/repository.py — Database Access Layer
================================================

This module provides the async SQLAlchemy engine, session factory, and
repository classes for database operations.

Why a repository pattern?
  - The agent loop never imports SQLAlchemy directly — it calls repo methods.
  - Easy to test: swap the repo with an in-memory or mock implementation.
  - Single place to add caching, soft-deletes, or audit trails.

The async engine uses asyncpg as the driver (postgresql+asyncpg://...).
We use SQLAlchemy's async_sessionmaker so every request gets its own session
with proper transaction isolation.

Usage:
    async with get_session() as session:
        repo = SessionRepository(session)
        await repo.save_session(agent_session, result)
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings
from app.core.logging import get_logger
from app.database.models import Base, Session as SessionRecord, MemoryEntry, ToolCallRecord

log = get_logger(__name__)

# ── Engine + session factory ───────────────────────────────────────────────────
# Initialised lazily so tests that don't use a DB don't need a running Postgres.
_engine = None
_session_factory = None


def get_engine():
    """Create (or return cached) async SQLAlchemy engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.database_url,
            echo=settings.app_debug,       # log SQL in debug mode
            pool_size=5,
            max_overflow=10,
            pool_timeout=30,
        )
        log.info("db_engine_created", url=settings.database_url.split("@")[-1])
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return (or create) the async session factory."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,  # objects usable after commit without refresh
        )
    return _session_factory


@asynccontextmanager
async def get_session() -> AsyncIterator[AsyncSession]:
    """
    Async context manager that provides a database session with auto-rollback on error.

    Usage:
        async with get_session() as session:
            repo = SessionRepository(session)
            await repo.save_session(...)
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def create_tables() -> None:
    """
    Create all tables defined in models.py.

    Call this at startup (in main.py lifespan) if you're not using Alembic migrations.
    In production, use Alembic instead for proper schema migration management.
    """
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    log.info("db_tables_created")


# ── Repository classes ─────────────────────────────────────────────────────────

class SessionRepository:
    """
    Data access layer for completed agent session records.

    All methods are async and operate within the provided session's transaction.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(
        self,
        session_id: str,
        user_message: str,
        final_response: str | None,
        status: str,
        iterations: int,
        total_tokens: int,
        duration_ms: float,
    ) -> SessionRecord:
        """Persist a completed agent session to PostgreSQL."""
        record = SessionRecord(
            id=session_id,
            user_message=user_message,
            final_response=final_response,
            status=status,
            iterations=iterations,
            total_tokens=total_tokens,
            duration_ms=duration_ms,
        )
        self._session.add(record)
        await self._session.flush()  # write to DB within current transaction
        log.info("session_saved_to_db", session_id=session_id)
        return record


class MemoryRepository:
    """
    Data access layer for long-term memory entries.

    Currently supports simple keyword search. Future: vector similarity search.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(self, content: str, session_id: str, keywords: str = "") -> MemoryEntry:
        """Save a new memory entry."""
        entry = MemoryEntry(
            content=content,
            keywords=keywords,
            session_id=session_id,
        )
        self._session.add(entry)
        await self._session.flush()
        return entry

    async def search(self, query: str, limit: int = 5) -> list[MemoryEntry]:
        """
        Simple keyword-based memory search.

        Queries the keywords column for any word in the query.
        Returns the most recent matching entries.

        Future: replace with pgvector cosine similarity search.
        """
        from sqlalchemy import select, or_
        words = [w.strip() for w in query.split() if len(w.strip()) > 3]
        if not words:
            return []

        conditions = [
            MemoryEntry.keywords.ilike(f"%{word}%") for word in words
        ]
        stmt = (
            select(MemoryEntry)
            .where(or_(*conditions))
            .order_by(MemoryEntry.created_at.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
