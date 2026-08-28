"""
agent/state.py — Agent State Models
======================================

These Pydantic models define all the data structures that flow through
the agent loop. They are the "data contract" between every component.

Why separate models here?
  - Single import location: agent.py, loop.py, memory.py all import from here.
  - Pydantic validation: malformed data fails fast with a clear error.
  - Serialisation: Pydantic can dump these to JSON for Redis/DB storage.

The distinction between models is important:

  AgentSession:       Mutable state for ONE agent run (one user message → one final reply).
                      Lives in RAM during the run, optionally cached to Redis.

  ConversationHistory: The ordered list of ALL messages in a session.
                      This is the short-term memory the LLM sees.

  AgentRunResult:     What the agent returns to the API layer after completing.
                      Immutable — a snapshot of the outcome.
"""

from datetime import datetime, UTC
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.llm.schemas import AgentMessage, MessageRole


# ── Status enum ────────────────────────────────────────────────────────────────

class AgentStatus(StrEnum):
    """
    Lifecycle state of an agent run.

    RUNNING:   The loop is iterating — tools may be executing.
    COMPLETED: The agent produced a final answer.
    ERROR:     The agent encountered an unrecoverable error.
    TIMEOUT:   The agent hit the iteration or wall-clock limit.
    CANCELLED: The run was externally interrupted.
    """
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


# ── Core state models ──────────────────────────────────────────────────────────

class AgentSession(BaseModel):
    """
    All mutable state for a single agent run.

    The loop reads and writes this object on every iteration.
    It is the "working memory" of the agent — distinct from the
    conversation history (which is the LLM's view of the world).

    Fields:
        session_id:     Unique ID for this run. Used as Redis key and DB FK.
        user_message:   The original instruction from the user.
        messages:       Full conversation history — sent to LLM every iteration.
        iteration:      Current loop iteration count.
        status:         Current lifecycle state.
        final_response: Set when the agent completes successfully.
        error:          Set when the agent fails.
        metadata:       Arbitrary key-value store for tools to communicate state.
        created_at:     When the session started.
        updated_at:     Last time the session was modified.
    """

    session_id: str = Field(default_factory=lambda: str(uuid4()))
    user_message: str
    messages: list[AgentMessage] = Field(default_factory=list)
    iteration: int = Field(default=0)
    status: AgentStatus = Field(default=AgentStatus.RUNNING)
    final_response: str | None = None
    error: str | None = None
    # Arbitrary metadata: tools can write intermediate results here.
    # Example: {"search_results": [...], "plan": ["step1", "step2"]}
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def add_user_message(self, content: str) -> None:
        """Append a user message to the conversation history."""
        self.messages.append(
            AgentMessage(role=MessageRole.USER, content=content)
        )
        self.touch()

    def add_assistant_message(self, content: str | None, tool_calls: list | None = None) -> None:
        """Append an assistant message (may include tool calls)."""
        from app.llm.schemas import ToolCall  # local import to avoid circular
        self.messages.append(
            AgentMessage(
                role=MessageRole.ASSISTANT,
                content=content,
                tool_calls=tool_calls,
            )
        )
        self.touch()

    def add_tool_result(self, tool_call_id: str, tool_name: str, content: str) -> None:
        """Append a tool result message so the LLM can read the output."""
        self.messages.append(
            AgentMessage(
                role=MessageRole.TOOL,
                content=content,
                tool_call_id=tool_call_id,
                name=tool_name,
            )
        )
        self.touch()

    def touch(self) -> None:
        """Update the updated_at timestamp."""
        self.updated_at = datetime.now(UTC)

    def mark_completed(self, response: str) -> None:
        """Transition to COMPLETED state with a final response."""
        self.status = AgentStatus.COMPLETED
        self.final_response = response
        self.touch()

    def mark_error(self, error: str) -> None:
        """Transition to ERROR state."""
        self.status = AgentStatus.ERROR
        self.error = error
        self.touch()

    def mark_timeout(self) -> None:
        """Transition to TIMEOUT state."""
        self.status = AgentStatus.TIMEOUT
        self.error = "Agent exceeded maximum iteration or time limit."
        self.touch()


class AgentRunResult(BaseModel):
    """
    The immutable final output of an agent run.

    This is what the FastAPI route returns to the user.
    We separate this from AgentSession to keep the API contract stable
    even if we change internal state fields.
    """
    session_id: str
    status: AgentStatus
    # The agent's final text answer.
    response: str
    # How many LLM calls were made (useful for billing/debugging).
    iterations: int
    # Total tokens consumed across all LLM calls in this run.
    total_tokens: int = 0
    duration_ms: float = 0.0
