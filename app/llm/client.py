"""
llm/client.py — Async LLM Client
==================================

This module provides a single, reusable `LLMClient` class that:
  1. Wraps the OpenAI async client.
  2. Translates our internal AgentMessage / ToolDefinition types into the
     exact format OpenAI expects.
  3. Parses the raw API response back into our provider-agnostic `LLMResponse`.
  4. Handles retries (with exponential backoff via tenacity) for transient errors.
  5. Enforces a configurable timeout.
  6. Logs every request and response for debugging.

Why a wrapper instead of calling openai directly?
  - Single place to change if we switch providers (Anthropic, Gemini, etc.)
  - Single place for retry logic, logging, and error normalisation.
  - Easily mockable in tests.

Architecture note:
  The client is STATELESS — it does not hold conversation history.
  History is managed by the agent loop and passed in on each call.
  This is important: the client is just a transport layer.
"""

import json
from typing import Any

from openai import AsyncOpenAI, APITimeoutError, APIConnectionError, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from app.core.config import get_settings
from app.core.logging import get_logger
from app.llm.schemas import (
    AgentMessage,
    FinishReason,
    LLMResponse,
    MessageRole,
    ToolCall,
    ToolCallFunction,
    ToolDefinition,
)

log = get_logger(__name__)


class LLMClient:
    """
    Async OpenAI client wrapper.

    Usage:
        client = LLMClient()
        response = await client.chat(
            messages=[AgentMessage(role="user", content="What is 2+2?")],
            system_prompt="You are a helpful assistant.",
        )
        print(response.content)  # "4"
    """

    def __init__(self) -> None:
        settings = get_settings()
        # AsyncOpenAI is the async version of the OpenAI client.
        # It natively supports custom base_url (e.g. for Ollama, vLLM, LocalAI).
        # `max_retries=0` because WE handle retries via tenacity for better control.
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout=settings.openai_timeout,
            max_retries=0,
        )
        self._model = settings.openai_model
        self._max_tokens = settings.openai_max_tokens
        self._temperature = settings.openai_temperature
        self._max_retries = settings.openai_max_retries

    async def chat(
        self,
        messages: list[AgentMessage],
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        force_tool: str | None = None,
    ) -> LLMResponse:
        """
        Send a chat completion request to the LLM and return a normalised response.

        Args:
            messages:      Conversation history (short-term memory).
            system_prompt: Optional system instruction. If provided, it is prepended
                           as the first message with role="system".
            tools:         Available tool definitions. If None, no tools are offered.
            force_tool:    If set, the model is forced to call this specific tool.
                           Useful when you need structured output.

        Returns:
            LLMResponse with content and/or tool_calls populated.

        Raises:
            LLMError: Wraps any API error after all retries are exhausted.
        """
        openai_messages = self._build_messages(messages, system_prompt)
        openai_tools = self._build_tools(tools)
        tool_choice = self._build_tool_choice(force_tool, tools)

        log.debug(
            "llm_request",
            model=self._model,
            message_count=len(openai_messages),
            tool_count=len(openai_tools) if openai_tools else 0,
        )

        raw_response = await self._call_with_retry(
            openai_messages, openai_tools, tool_choice
        )

        response = self._parse_response(raw_response)

        log.debug(
            "llm_response",
            finish_reason=response.finish_reason,
            has_tool_calls=response.has_tool_calls,
            total_tokens=response.total_tokens,
        )

        return response

    # ── Private helpers ────────────────────────────────────────────────────────

    def _build_messages(
        self,
        messages: list[AgentMessage],
        system_prompt: str | None,
    ) -> list[dict[str, Any]]:
        """
        Convert our AgentMessage objects to the OpenAI dict format.

        The system prompt is always first if provided.
        """
        result: list[dict[str, Any]] = []

        if system_prompt:
            result.append({"role": "system", "content": system_prompt})

        for msg in messages:
            result.append(msg.to_openai_dict())

        return result

    def _build_tools(
        self, tools: list[ToolDefinition] | None
    ) -> list[dict[str, Any]] | None:
        """Convert our ToolDefinition objects to the OpenAI tools format."""
        if not tools:
            return None
        return [tool.to_openai_dict() for tool in tools]

    def _build_tool_choice(
        self,
        force_tool: str | None,
        tools: list[ToolDefinition] | None,
    ) -> str | dict[str, Any] | None:
        """
        Build the tool_choice parameter.

        - None        → "auto" (model decides whether to call a tool)
        - force_tool  → {"type": "function", "function": {"name": "..."}}
        """
        if not tools:
            return None
        if force_tool:
            return {"type": "function", "function": {"name": force_tool}}
        return "auto"

    @retry(
        # Retry on transient network/rate errors, but not on auth errors.
        retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError)),
        stop=stop_after_attempt(3),  # loaded from settings in __init__ but tenacity needs it here
        wait=wait_exponential(multiplier=1, min=2, max=30),
        before_sleep=before_sleep_log(log, "warning"),  # type: ignore[arg-type]
        reraise=True,
    )
    async def _call_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
    ) -> Any:
        """
        Make the actual API call, retrying on transient failures.

        tenacity handles:
          - Exponential backoff (2s, 4s, 8s… up to 30s between retries)
          - Logging before each sleep (so you can see "Retrying in 4s…")
          - Re-raising the error after max_retries are exhausted
        """
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }
        if tools:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        return await self._client.chat.completions.create(**kwargs)

    def _parse_response(self, raw: Any) -> LLMResponse:
        """
        Translate the raw OpenAI response into our LLMResponse type.

        This is the only place in the codebase that knows about the OpenAI SDK's
        internal type structure. If OpenAI changes their response format, we only
        fix it here.
        """
        choice = raw.choices[0]
        message = choice.message

        # Parse tool calls if present.
        tool_calls: list[ToolCall] = []
        if message.tool_calls:
            for tc in message.tool_calls:
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        type=tc.type,
                        function=ToolCallFunction(
                            name=tc.function.name,
                            arguments=tc.function.arguments,
                        ),
                    )
                )

        # Map finish reason.
        finish_reason_map = {
            "stop": FinishReason.STOP,
            "tool_calls": FinishReason.TOOL_CALLS,
            "length": FinishReason.LENGTH,
        }
        finish_reason = finish_reason_map.get(
            choice.finish_reason or "stop", FinishReason.STOP
        )

        # Token usage (may be None if streaming).
        usage = raw.usage
        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )


class LLMError(Exception):
    """
    Raised when the LLM call fails after all retries.

    The agent loop catches this and decides whether to:
      a) retry with a simpler message
      b) return an error response to the user
    """
    pass
