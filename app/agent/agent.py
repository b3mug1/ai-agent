"""
agent/agent.py — AgentRunner (Public Interface)
================================================

AgentRunner is the facade that the FastAPI route talks to.
It wires together all components and presents a single clean method:

    result = await runner.run("Compute 17 * 23 + sqrt(144)")

Changes in this version:
  - Memory context retrieval: before running, we query long-term memory for
    relevant past context and inject it into the system prompt via the planner.
  - This enables the agent to "remember" things across sessions.
"""

import structlog.contextvars

from app.agent.loop import AgentLoop
from app.agent.memory import MemoryManager
from app.agent.planner import build_system_prompt
from app.agent.state import AgentRunResult, AgentSession
from app.core.logging import get_logger
from app.llm.client import LLMClient
from app.tools.registry import ToolRegistry

log = get_logger(__name__)


class AgentRunner:
    """
    The single entry point for running an agent.

    Initialised once at application startup (see main.py lifespan).
    All requests share the same instance (the LLM client and tool registry
    are stateless, so this is safe).
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        registry: ToolRegistry | None = None,
        memory: MemoryManager | None = None,
    ) -> None:
        from app.tools.registry import registry as global_registry

        self._llm = llm or LLMClient()
        self._registry = registry or global_registry
        self._memory = memory or MemoryManager()

    async def run(
        self,
        message: str,
        session_id: str | None = None,
    ) -> AgentRunResult:
        """
        Run the agent for a single user message.

        Args:
            message:    The natural-language instruction from the user.
            session_id: Optional. Provide to continue an existing session.

        Returns:
            AgentRunResult with the final response and metadata.
        """
        # ── 1. Create or resume session ────────────────────────────────────────
        session = await self._get_or_create_session(message, session_id)

        # ── 2. Bind session_id to all log lines in this request ────────────────
        structlog.contextvars.bind_contextvars(session_id=session.session_id)

        log.info("agent_run_start", message=message[:100], session_id=session.session_id)

        # ── 3. Retrieve relevant past context (Layer 4 memory) ─────────────────
        # Query PostgreSQL for memories relevant to the user's message.
        # This is injected into the system prompt so the LLM has context
        # from past sessions without the messages being in the history.
        past_context = await self._memory.format_context_for_prompt(message)
        if past_context:
            log.info("context_retrieved", length=len(past_context))

        # Store past_context in session metadata so the loop can access it.
        session.metadata["past_context"] = past_context

        # ── 4. Add user message to history ─────────────────────────────────────
        session.add_user_message(message)

        # ── 5. Run the loop ────────────────────────────────────────────────────
        loop = AgentLoop(llm=self._llm, registry=self._registry)
        result = await loop.run(session)

        # ── 6. Track total tokens in session metadata ──────────────────────────
        session.metadata["total_tokens"] = result.total_tokens

        # ── 7. Persist session to Redis (for resumption) ───────────────────────
        await self._memory.save_session(session)

        # ── 8. Persist summary to long-term memory (PostgreSQL) ────────────────
        await self._memory.save_session_summary(session)

        # ── 9. Clear per-request log context ──────────────────────────────────
        structlog.contextvars.unbind_contextvars("session_id")

        log.info(
            "agent_run_complete",
            session_id=result.session_id,
            status=result.status,
            iterations=result.iterations,
            duration_ms=result.duration_ms,
        )

        return result

    async def _get_or_create_session(
        self, message: str, session_id: str | None
    ) -> AgentSession:
        """Load an existing session from Redis or create a fresh one."""
        if session_id:
            existing = await self._memory.load_session(session_id)
            if existing:
                log.info("session_resumed", session_id=session_id)
                return existing
            log.info("session_not_found_creating_new", requested_id=session_id)

        session = AgentSession(user_message=message)
        log.info("session_created", session_id=session.session_id)
        return session
