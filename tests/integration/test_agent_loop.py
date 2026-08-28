"""
tests/integration/test_agent_loop.py — Integration Tests for the Agent Loop
==============================================================================

These tests verify the full agent loop behaviour WITHOUT calling the real LLM.
We use a mock LLM client that returns pre-scripted responses, so tests are:
  - Fast (no network calls)
  - Deterministic (no LLM randomness)
  - Cheap (no API costs)

What we test:
  1. Simple direct response (no tool calls needed)
  2. One tool call → result → final answer
  3. Multiple tool calls in one turn
  4. Max iteration guard (loop stops at limit)
  5. Tool error → LLM gets error → recovers

Architecture of the mock:
  FakeLLMClient.chat() returns responses from a pre-loaded queue.
  The queue is loaded with exactly the responses we expect the LLM to produce.
  This lets us simulate any LLM behaviour deterministically.
"""

import json
import pytest
from collections import deque
from unittest.mock import AsyncMock

from app.agent.loop import AgentLoop
from app.agent.state import AgentSession, AgentStatus
from app.llm.schemas import (
    AgentMessage,
    FinishReason,
    LLMResponse,
    MessageRole,
    ToolCall,
    ToolCallFunction,
)
from app.tools.base import ToolPermission
from app.tools.registry import ToolRegistry
from app.tools.calculator import calculator


# ── Test fixtures ──────────────────────────────────────────────────────────────

def make_text_response(content: str) -> LLMResponse:
    """Create an LLM response that is a final text answer (no tool calls)."""
    return LLMResponse(
        content=content,
        tool_calls=[],
        finish_reason=FinishReason.STOP,
        total_tokens=50,
    )


def make_tool_call_response(tool_name: str, args: dict, call_id: str = "call-1") -> LLMResponse:
    """Create an LLM response that requests a tool call."""
    return LLMResponse(
        content=None,  # no text when calling tools
        tool_calls=[
            ToolCall(
                id=call_id,
                type="function",
                function=ToolCallFunction(
                    name=tool_name,
                    arguments=json.dumps(args),
                ),
            )
        ],
        finish_reason=FinishReason.TOOL_CALLS,
        total_tokens=40,
    )


class FakeLLMClient:
    """
    A mock LLM client that returns scripted responses from a queue.

    Usage:
        client = FakeLLMClient([
            make_tool_call_response("calculator", {"expression": "2+2"}),
            make_text_response("The answer is 4."),
        ])
    """
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._queue: deque[LLMResponse] = deque(responses)

    async def chat(self, messages, system_prompt=None, tools=None, force_tool=None) -> LLMResponse:
        if not self._queue:
            raise RuntimeError("FakeLLMClient ran out of scripted responses!")
        return self._queue.popleft()


@pytest.fixture
def test_registry() -> ToolRegistry:
    """A fresh ToolRegistry with only the calculator registered."""
    reg = ToolRegistry()
    reg.register(calculator)
    return reg


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestAgentLoopDirect:
    """Tests where the LLM answers directly without tool calls."""

    @pytest.mark.asyncio
    async def test_simple_direct_response(self, test_registry):
        """Agent produces a final answer in one iteration."""
        llm = FakeLLMClient([make_text_response("Hello! How can I help you?")])
        loop = AgentLoop(llm=llm, registry=test_registry)

        session = AgentSession(user_message="Hello")
        session.add_user_message("Hello")

        result = await loop.run(session)

        assert result.status == AgentStatus.COMPLETED
        assert result.response == "Hello! How can I help you?"
        assert result.iterations == 1


class TestAgentLoopWithTools:
    """Tests where the LLM uses tools."""

    @pytest.mark.asyncio
    async def test_one_tool_call_then_answer(self, test_registry):
        """LLM calls calculator, gets result, produces final answer."""
        llm = FakeLLMClient([
            # Iteration 1: LLM calls the calculator
            make_tool_call_response("calculator", {"expression": "2 + 2"}, "call-1"),
            # Iteration 2: LLM receives result, gives final answer
            make_text_response("2 + 2 = 4"),
        ])
        loop = AgentLoop(llm=llm, registry=test_registry)

        session = AgentSession(user_message="What is 2 + 2?")
        session.add_user_message("What is 2 + 2?")

        result = await loop.run(session)

        assert result.status == AgentStatus.COMPLETED
        assert result.response == "2 + 2 = 4"
        assert result.iterations == 2

        # Verify the conversation history has the right structure.
        roles = [m.role for m in session.messages]
        assert MessageRole.USER in roles
        assert MessageRole.ASSISTANT in roles
        assert MessageRole.TOOL in roles

    @pytest.mark.asyncio
    async def test_tool_result_in_history(self, test_registry):
        """Verify the tool result is added to conversation history correctly."""
        llm = FakeLLMClient([
            make_tool_call_response("calculator", {"expression": "sqrt(144)"}, "call-1"),
            make_text_response("The square root of 144 is 12."),
        ])
        loop = AgentLoop(llm=llm, registry=test_registry)

        session = AgentSession(user_message="sqrt(144)")
        session.add_user_message("sqrt(144)")

        await loop.run(session)

        # Find the tool result message
        tool_msgs = [m for m in session.messages if m.role == MessageRole.TOOL]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].tool_call_id == "call-1"
        assert "12" in tool_msgs[0].content


class TestAgentLoopSafety:
    """Tests for loop safety mechanisms."""

    @pytest.mark.asyncio
    async def test_max_iterations_timeout(self, test_registry, monkeypatch):
        """Loop stops at max_iterations and marks session as TIMEOUT."""
        from unittest.mock import MagicMock

        fake_settings = MagicMock()
        fake_settings.agent_max_iterations = 2
        fake_settings.agent_timeout = 300
        fake_settings.agent_enable_dangerous_tools = False

        # Patch get_settings in the loop module so it returns our fake settings
        # when run() calls it. Also clear the lru_cache first.
        from app.core.config import get_settings
        get_settings.cache_clear()
        monkeypatch.setattr("app.agent.loop.get_settings", lambda: fake_settings)
        monkeypatch.setattr("app.tools.registry.get_settings", lambda: fake_settings)

        # The LLM keeps calling a tool forever (infinite loop simulation)
        responses = [
            make_tool_call_response("calculator", {"expression": "1+1"}, f"call-{i}")
            for i in range(10)  # more than max_iterations
        ]
        llm = FakeLLMClient(responses)
        loop = AgentLoop(llm=llm, registry=test_registry)

        session = AgentSession(user_message="Never-ending task")
        session.add_user_message("Never-ending task")

        result = await loop.run(session)

        assert result.status == AgentStatus.TIMEOUT
        assert result.iterations <= 2

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_result(self, test_registry):
        """If LLM calls a non-existent tool, it gets an error result."""
        llm = FakeLLMClient([
            make_tool_call_response("nonexistent_tool", {}, "call-1"),
            make_text_response("I see the tool is not available."),
        ])
        loop = AgentLoop(llm=llm, registry=test_registry)

        session = AgentSession(user_message="Use a tool that doesn't exist")
        session.add_user_message("Use a tool that doesn't exist")

        result = await loop.run(session)

        # The loop should continue after the error (LLM recovers)
        assert result.status == AgentStatus.COMPLETED
        assert result.iterations == 2

        # Verify the error was added to history
        tool_msgs = [m for m in session.messages if m.role == MessageRole.TOOL]
        assert len(tool_msgs) == 1
        assert "does not exist" in tool_msgs[0].content
