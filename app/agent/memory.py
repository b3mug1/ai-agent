"""
agent/memory.py — Memory Manager (Full Implementation)
=======================================================

Manages all four memory layers:

  Layer 1: Conversation History (in AgentSession.messages)
    - The raw list of AgentMessage objects.
    - Passed to the LLM on every iteration.
    - Managed directly by AgentSession — no code here.

  Layer 2: Session State Cache (Redis)
    - Full AgentSession serialised to JSON.
    - Key: f"session:{session_id}"
    - TTL: REDIS_SESSION_TTL (default 24h)
    - Purpose: resume interrupted sessions.
    - Gracefully degraded: if Redis is down, sessions work but don't persist.

  Layer 3: Long-term Memory (PostgreSQL)
    - After each successful run, we save a summary to the `memory_entries` table.
    - Also save the full session record to the `sessions` table.
    - Future sessions retrieve relevant memories via keyword search.
    - Purpose: cross-session context and learning.

  Layer 4: Retrieved Context
    - Before starting a run, query PostgreSQL for memories relevant to the
      user's message. Inject them into the system prompt.
    - Currently: keyword search. Future: pgvector cosine similarity.
    - Purpose: give the LLM relevant past context without sending all history.

The memory manager is intentionally lenient: if Redis or PostgreSQL is down,
it logs a warning but does NOT fail the request. The agent still works,
just without persistence.
"""

import json
from typing import Any

from app.agent.state import AgentSession, AgentRunResult
from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger(__name__)

try:
    import redis.asyncio as aioredis
    _REDIS_AVAILABLE = True
except ImportError:
    _REDIS_AVAILABLE = False


class MemoryManager:
    """
    Manages session persistence and long-term memory retrieval.

    Designed to be lenient: operations fail-safe (warn + continue) rather
    than raising exceptions that would break the agent loop.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._redis: Any = None

    # ── Redis connection (lazy) ────────────────────────────────────────────────

    async def _get_redis(self) -> Any:
        """Lazily connect to Redis. Returns None if unavailable."""
        if not _REDIS_AVAILABLE:
            return None
        if self._redis is None:
            try:
                self._redis = aioredis.from_url(
                    self._settings.redis_url,
                    encoding="utf-8",
                    decode_responses=True,
                )
                await self._redis.ping()
                log.info("redis_connected", url=self._settings.redis_url)
            except Exception as e:
                log.warning("redis_unavailable", error=str(e))
                self._redis = None
        return self._redis

    # ── Layer 2: Redis session cache ───────────────────────────────────────────

    async def save_session(self, session: AgentSession) -> bool:
        """
        Serialise and store AgentSession in Redis.

        Returns:
            True if saved, False if Redis is unavailable.
        """
        redis = await self._get_redis()
        if redis is None:
            return False
        try:
            key = f"session:{session.session_id}"
            await redis.setex(
                name=key,
                time=self._settings.redis_session_ttl,
                value=session.model_dump_json(),
            )
            log.debug("session_saved_redis", session_id=session.session_id)
            return True
        except Exception as e:
            log.warning("session_save_failed_redis", session_id=session.session_id, error=str(e))
            return False

    async def load_session(self, session_id: str) -> AgentSession | None:
        """Load an AgentSession from Redis by ID."""
        redis = await self._get_redis()
        if redis is None:
            return None
        try:
            key = f"session:{session_id}"
            raw = await redis.get(key)
            if raw is None:
                return None
            session = AgentSession.model_validate_json(raw)
            log.debug("session_loaded_redis", session_id=session_id)
            return session
        except Exception as e:
            log.warning("session_load_failed_redis", session_id=session_id, error=str(e))
            return None

    async def delete_session(self, session_id: str) -> None:
        """Remove a session from Redis."""
        redis = await self._get_redis()
        if redis is None:
            return
        try:
            await redis.delete(f"session:{session_id}")
        except Exception as e:
            log.warning("session_delete_failed", session_id=session_id, error=str(e))

    # ── Layer 3: Long-term memory (PostgreSQL) ─────────────────────────────────

    async def save_session_summary(self, session: AgentSession) -> None:
        """
        Persist a completed session to PostgreSQL long-term memory.

        Saves two records:
          1. sessions table: full run metadata (status, tokens, duration).
          2. memory_entries table: the final response as a retrievable memory
             (keyword-indexed for future context retrieval).

        Gracefully skipped if the database is not available.
        """
        try:
            from app.database.repository import get_session as get_db_session, SessionRepository, MemoryRepository
            from datetime import datetime, UTC

            async with get_db_session() as db:
                session_repo = SessionRepository(db)
                memory_repo = MemoryRepository(db)

                # Save session record.
                duration_ms = (
                    (session.updated_at - session.created_at).total_seconds() * 1000
                )
                await session_repo.save(
                    session_id=session.session_id,
                    user_message=session.user_message,
                    final_response=session.final_response,
                    status=session.status,
                    iterations=session.iteration,
                    total_tokens=session.metadata.get("total_tokens", 0),
                    duration_ms=duration_ms,
                )

                # Save a long-term memory entry if the session completed successfully.
                if session.final_response and session.status == "completed":
                    # Build keyword string from user message + response for search.
                    keywords = self._extract_keywords(
                        session.user_message + " " + session.final_response
                    )
                    memory_content = (
                        f"User asked: {session.user_message}\n"
                        f"Agent answered: {session.final_response}"
                    )
                    await memory_repo.save(
                        content=memory_content,
                        session_id=session.session_id,
                        keywords=keywords,
                    )

            log.info("session_saved_to_db", session_id=session.session_id)

        except ImportError:
            # Database module not available (no SQLAlchemy installed etc.)
            log.debug("db_not_available_skipping_session_save")
        except Exception as e:
            # Database might be down — log but don't break the request.
            log.warning("session_save_db_failed", session_id=session.session_id, error=str(e))

    # ── Layer 4: Retrieved context ─────────────────────────────────────────────

    async def retrieve_relevant_context(self, query: str, limit: int = 3) -> list[str]:
        """
        Retrieve relevant past memories for the current query from PostgreSQL.

        Uses simple keyword matching. Returns a list of memory strings
        that can be injected into the system prompt.

        Args:
            query: The user's current message.
            limit: Max number of memories to retrieve.

        Returns:
            List of relevant memory strings (may be empty).
        """
        try:
            from app.database.repository import get_session as get_db_session, MemoryRepository

            async with get_db_session() as db:
                repo = MemoryRepository(db)
                entries = await repo.search(query=query, limit=limit)
                return [entry.content for entry in entries]

        except Exception as e:
            log.debug("context_retrieval_failed", error=str(e))
            return []

    # ── Utilities ──────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_keywords(text: str) -> str:
        """
        Extract meaningful keywords from text for database indexing.

        Simple approach: take all words longer than 4 characters, lowercase,
        unique, sorted. Good enough for basic keyword search.

        Future: use an NLP library (spaCy, NLTK) or LLM to extract
        named entities and key topics.
        """
        import re
        words = re.findall(r"\b[a-zA-Z]{4,}\b", text)
        keywords = sorted(set(w.lower() for w in words))
        return " ".join(keywords[:50])  # cap at 50 keywords

    async def format_context_for_prompt(self, query: str) -> str:
        """
        Retrieve memories and format them for injection into the system prompt.

        Args:
            query: The user's current message.

        Returns:
            A formatted string to prepend to the system prompt, or empty string.
        """
        memories = await self.retrieve_relevant_context(query)
        if not memories:
            return ""

        memory_lines = "\n".join(f"  - {m[:200]}" for m in memories)
        return (
            f"\n## Relevant Past Context\n"
            f"The following is from your previous interactions "
            f"(may be helpful for the current task):\n"
            f"{memory_lines}\n"
        )
