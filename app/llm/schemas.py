"""
llm/schemas.py — LLM Message & Response Types
===============================================

These Pydantic models are the contract between our agent and the LLM.
They mirror the OpenAI Chat Completions API format but are provider-agnostic:
if we switch to Anthropic or Gemini later, we only change the client, not these.

Why not use the OpenAI SDK types directly?
  - Vendor lock-in: our agent logic should not import `openai` everywhere.
  - Testability: we can construct fake responses in tests without mocking the SDK.
  - Clarity: our models only expose what we actually need.

Message flow:
    User message → AgentMessage(role="user", content="…")
    LLM response → LLMResponse(content="…", tool_calls=[…])
    Tool result  → AgentMessage(role="tool", content="…", tool_call_id="…")
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


# ── Role enum ─────────────────────────────────────────────────────────────────

class MessageRole(StrEnum):
    """
    The role of a message in the conversation.

    OpenAI Chat Completions uses these four roles. We follow the same convention.
    - system:    Instructions to the model (persona, capabilities, constraints).
    - user:      Human input.
    - assistant: Model output (may contain text and/or tool calls).
    - tool:      The result of a tool call, referenced by tool_call_id.
    """
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


# ── Tool call schemas ──────────────────────────────────────────────────────────

class ToolCallFunction(BaseModel):
    """The function part of a tool call — name + JSON-encoded arguments."""
    name: str = Field(description="The tool's registered name")
    # OpenAI sends arguments as a JSON string, not a parsed dict.
    # We parse it lazily in the tool executor.
    arguments: str = Field(description="JSON-encoded arguments string")


class ToolCall(BaseModel):
    """
    A single tool invocation requested by the LLM.

    The LLM never *runs* tools — it requests them by emitting structured JSON.
    Our agent loop extracts these calls and executes them.
    """
    id: str = Field(description="Unique ID for this tool call (used in tool result messages)")
    type: str = Field(default="function")
    function: ToolCallFunction


# ── Message schemas ───────────────────────────────────────────────────────────

class AgentMessage(BaseModel):
    """
    A single message in the conversation history.

    This is what we send to the LLM on every iteration.
    The full list of messages IS the agent's short-term memory.
    """
    role: MessageRole
    content: str | None = Field(default=None)  # None when role=assistant with tool calls
    # Only present when role=assistant and the model called a tool.
    tool_calls: list[ToolCall] | None = Field(default=None)
    # Only present when role=tool. Links this result back to the ToolCall that triggered it.
    tool_call_id: str | None = Field(default=None)
    # Human-readable name for tool result messages.
    name: str | None = Field(default=None)

    def to_openai_dict(self) -> dict[str, Any]:
        """
        Serialize this message into the format the OpenAI API expects.

        OpenAI is strict about the shape of tool messages, so we build it
        manually rather than relying on model_dump() with exclude_none=True.
        """
        base: dict[str, Any] = {"role": self.role}

        if self.role == MessageRole.TOOL:
            # Tool result messages MUST have tool_call_id and content.
            base["tool_call_id"] = self.tool_call_id
            base["content"] = self.content or ""
            if self.name:
                base["name"] = self.name

        elif self.role == MessageRole.ASSISTANT:
            # Assistant messages may have content, tool_calls, or both.
            if self.content is not None:
                base["content"] = self.content
            if self.tool_calls:
                base["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in self.tool_calls
                ]
        else:
            # system or user: just role + content.
            base["content"] = self.content or ""

        return base


# ── Tool definition schema ────────────────────────────────────────────────────

class ToolParameter(BaseModel):
    """JSON Schema for a single parameter of a tool."""
    type: str
    description: str
    enum: list[str] | None = None  # for string enums


class ToolDefinition(BaseModel):
    """
    The JSON Schema that tells the LLM what tools are available.

    This is sent to the LLM alongside the messages so it knows how to call tools.
    We generate these automatically from Python function signatures in tools/base.py.
    """
    name: str
    description: str
    parameters: dict[str, Any] = Field(
        description="Full JSON Schema object describing the tool's input"
    )

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize into the format OpenAI's tool_choice API expects."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ── LLM response schema ───────────────────────────────────────────────────────

class FinishReason(StrEnum):
    """
    Why the LLM stopped generating.

    - stop:       Normal completion — model has finished its response.
    - tool_calls: Model wants to call one or more tools before continuing.
    - length:     Hit the max_tokens limit (often means response was cut off).
    - error:      Our wrapper adds this when the API call failed.
    """
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    ERROR = "error"


class LLMResponse(BaseModel):
    """
    Normalised response from the LLM client.

    Regardless of which SDK version or provider we use, the agent loop
    always receives this shape.
    """
    # Text content. None when the model only emitted tool calls.
    content: str | None
    # Tool calls the model wants us to execute. Empty list = text response.
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: FinishReason
    # Token usage for cost tracking and context window management.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def has_tool_calls(self) -> bool:
        """True if the LLM wants to call at least one tool."""
        return len(self.tool_calls) > 0

    @property
    def is_done(self) -> bool:
        """
        True if the LLM produced a final text response (no more tool calls).
        The agent loop uses this to decide when to stop iterating.
        """
        return self.finish_reason == FinishReason.STOP and not self.has_tool_calls
