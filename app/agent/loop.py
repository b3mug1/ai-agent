"""
agent/loop.py — The Core ReAct Agent Loop
===========================================

This is the most important file in the entire project.
Every other component exists to serve this loop.

The ReAct (Reason + Act) loop:

    while not done:
        1. Build the full message context (system prompt + history)
        2. Call the LLM with available tools
        3. If LLM wants to call a tool:
              a. Execute the tool via the registry
              b. Add tool result to history
              c. Continue to next iteration
        4. If LLM produced a final answer:
              a. Mark session as completed
              b. Return the answer
        5. If max iterations reached → timeout
        6. If wall-clock exceeded → timeout

Why an explicit loop vs. recursion?
  - Recursion has a stack limit. An agent that needs 50 tool calls would stack-overflow.
  - A loop is easier to inspect, debug, and add observability to.
  - We can check invariants (iteration count, timeout) at a well-defined point.

Why do we send ALL messages to the LLM every iteration?
  - This is the "conversation window" pattern. The LLM has no memory between calls —
    we simulate memory by sending the full history each time.
  - It's expensive in tokens but necessary for coherent multi-step reasoning.
  - In production you'd add a summarisation step to compress long histories.

Error recovery strategy:
  - Tool execution errors → inject error as tool result, let LLM reason about it.
  - LLM API errors → retry via tenacity in the LLM client.
  - Unexpected exceptions → catch, log, mark session as ERROR.
  - Max iterations → mark session as TIMEOUT with a clear explanation.
"""

import asyncio
import time
from typing import Any

from app.agent.planner import build_system_prompt, build_error_recovery_message
from app.agent.state import AgentRunResult, AgentSession, AgentStatus
from app.core.config import get_settings
from app.core.logging import get_logger
from app.llm.client import LLMClient
from app.llm.schemas import AgentMessage, MessageRole, ToolCall
from app.tools.base import ToolPermission
from app.tools.registry import ToolRegistry

log = get_logger(__name__)


class AgentLoop:
    """
    Executes the ReAct loop for a single agent session.

    One AgentLoop instance is created per agent run (per POST /agent/chat request).
    It is NOT a singleton — it holds mutable run state.

    Args:
        llm:      The LLM client to use for completions.
        registry: The tool registry to use for tool execution.
    """

    def __init__(self, llm: LLMClient, registry: ToolRegistry) -> None:
        self._llm = llm
        self._registry = registry
        # Accumulated token count across all LLM calls in this run.
        self._total_tokens = 0

    async def run(self, session: AgentSession) -> AgentRunResult:
        """
        Run the agent loop until completion, timeout, or error.

        This is the ONLY public method. The agent runner calls this once per request.

        Args:
            session: Mutable session state. Modified in place as the loop progresses.

        Returns:
            AgentRunResult — immutable final outcome.
        """
        start_time = time.monotonic()
        settings = get_settings()
        max_iter = settings.agent_max_iterations
        timeout = settings.agent_timeout

        log.info(
            "agent_loop_start",
            session_id=session.session_id,
            user_message=session.user_message[:100],
            max_iterations=max_iter,
        )

        # ── Get available tools ────────────────────────────────────────────────
        # We offer RESTRICTED and below by default (no dangerous tools).
        available_tools = self._registry.get_definitions(
            max_permission=ToolPermission.RESTRICTED
        )

        # ── Build system prompt (injecting tool list + past context) ──────────
        past_context = session.metadata.get("past_context", "")
        system_prompt = build_system_prompt(available_tools, past_context=past_context)

        # ── Main loop ─────────────────────────────────────────────────────────
        try:
            while session.iteration < max_iter:
                # ── Check wall-clock timeout ───────────────────────────────────
                elapsed = time.monotonic() - start_time
                if elapsed > timeout:
                    log.warning(
                        "agent_timeout",
                        session_id=session.session_id,
                        elapsed_s=elapsed,
                    )
                    session.mark_timeout()
                    break

                session.iteration += 1

                log.info(
                    "agent_iteration",
                    session_id=session.session_id,
                    iteration=session.iteration,
                    message_count=len(session.messages),
                )

                # ── LLM call ───────────────────────────────────────────────────
                llm_response = await self._llm.chat(
                    messages=session.messages,
                    system_prompt=system_prompt,
                    tools=available_tools if available_tools else None,
                )

                # Track token usage across iterations.
                self._total_tokens += llm_response.total_tokens

                # ── Handle the LLM response ────────────────────────────────────

                if llm_response.has_tool_calls:
                    # The LLM wants to call one or more tools.
                    await self._handle_tool_calls(
                        session=session,
                        tool_calls=llm_response.tool_calls,
                        assistant_content=llm_response.content,
                    )
                    # After tool calls, loop back for the next LLM call.
                    continue

                elif llm_response.is_done:
                    # The LLM produced a final text response — we're done.
                    final_response = llm_response.content or "Task completed."

                    log.info(
                        "agent_completed",
                        session_id=session.session_id,
                        iterations=session.iteration,
                        total_tokens=self._total_tokens,
                    )

                    session.mark_completed(final_response)
                    break

                else:
                    # Unexpected: finish_reason=length or something weird.
                    # Treat as an error and inject a recovery message.
                    log.warning(
                        "agent_unexpected_finish",
                        finish_reason=llm_response.finish_reason,
                        session_id=session.session_id,
                    )
                    error_msg = build_error_recovery_message(
                        f"Unexpected finish reason: {llm_response.finish_reason}",
                        session.iteration,
                    )
                    session.add_user_message(error_msg)

            else:
                # Loop exhausted max_iterations without completing.
                log.warning(
                    "agent_max_iterations_reached",
                    session_id=session.session_id,
                    iterations=session.iteration,
                )
                session.mark_timeout()

        except Exception as e:
            # Catch-all for unexpected errors (not LLM API errors, which tenacity handles).
            log.exception("agent_loop_error", session_id=session.session_id, error=str(e))
            session.mark_error(str(e))

        # ── Build final result ─────────────────────────────────────────────────
        duration_ms = (time.monotonic() - start_time) * 1000

        if session.status == AgentStatus.COMPLETED:
            response_text = session.final_response or "Done."
        elif session.status == AgentStatus.TIMEOUT:
            response_text = (
                f"I reached my processing limit after {session.iteration} steps. "
                "The task may be too complex or the goal could not be reached. "
                f"Last known error: {session.error}"
            )
        else:
            response_text = f"An error occurred: {session.error}"

        return AgentRunResult(
            session_id=session.session_id,
            status=session.status,
            response=response_text,
            iterations=session.iteration,
            total_tokens=self._total_tokens,
            duration_ms=round(duration_ms, 2),
        )

    async def _handle_tool_calls(
        self,
        session: AgentSession,
        tool_calls: list[ToolCall],
        assistant_content: str | None,
    ) -> None:
        """
        Execute all tool calls requested by the LLM and add results to history.

        Important: we FIRST add the assistant message (with tool_calls), THEN
        add each tool result. This order is required by the OpenAI API.

        Why execute tool calls concurrently?
          If the LLM requests multiple independent tools in one turn (e.g.,
          "search for X" AND "calculate Y"), we can run them in parallel
          via asyncio.gather. This is much faster than sequential execution.

        Args:
            session:           The mutable session state to update.
            tool_calls:        The list of tool calls from the LLM response.
            assistant_content: Any text the LLM included alongside the tool calls.
        """
        from app.llm.schemas import ToolCall as TC  # avoid re-import confusion

        # 1. Add the assistant message that contains the tool calls.
        #    This MUST happen before the tool result messages.
        session.add_assistant_message(
            content=assistant_content,
            tool_calls=tool_calls,
        )

        log.info(
            "tool_calls_requested",
            session_id=session.session_id,
            tools=[tc.function.name for tc in tool_calls],
        )

        # 2. Execute all tool calls (concurrently for independence).
        tasks = [
            self._registry.execute(
                tool_name=tc.function.name,
                tool_call_id=tc.id,
                arguments=tc.function.arguments,
                max_permission=ToolPermission.RESTRICTED,
            )
            for tc in tool_calls
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 3. Add each tool result to the conversation history.
        for tool_call, result in zip(tool_calls, results):
            if isinstance(result, Exception):
                # asyncio.gather with return_exceptions=True returns exceptions
                # as values rather than raising them — handle gracefully.
                error_output = f"Tool execution raised an exception: {result}"
                log.warning(
                    "tool_exception",
                    tool=tool_call.function.name,
                    error=error_output,
                )
                session.add_tool_result(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.function.name,
                    content=error_output,
                )
            else:
                log.info(
                    "tool_result",
                    tool=result.tool_name,
                    success=result.success,
                    output_preview=result.output[:200],
                )
                session.add_tool_result(
                    tool_call_id=result.tool_call_id,
                    tool_name=result.tool_name,
                    content=result.output,
                )
