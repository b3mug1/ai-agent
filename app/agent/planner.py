"""
agent/planner.py — System Prompt Builder
==========================================

The "planner" is not a separate AI model — it's the craft of writing a system
prompt that makes the LLM behave like a planning, tool-using agent.

This is one of the most impactful parts of any agent. The system prompt:
  1. Defines the agent's persona and capabilities.
  2. Explains the ReAct pattern (Reason before acting).
  3. Lists available tools and their purpose.
  4. Sets safety boundaries.
  5. Tells the model how to signal completion.

Design choices:
  - The system prompt is DYNAMIC: it includes the current tool list, so if you
    add a new tool and restart, the LLM immediately knows about it.
  - We use XML-like tags (<thinking>, <plan>) to encourage the model to
    externalise its reasoning. This dramatically improves tool selection quality.
  - We include explicit instructions for error recovery: "if a tool fails, reason
    about why and try a different approach."

Architecture note:
  The planner has NO state — it's a pure function from (tools, context) → str.
  This makes it trivially testable and composable.
"""

from app.llm.schemas import ToolDefinition


SYSTEM_PROMPT_TEMPLATE = """\
You are an autonomous AI agent with access to a set of tools. Your job is to \
complete the user's goal by reasoning step-by-step and using tools as needed.

## Your Reasoning Process (ReAct Pattern)

For EVERY action you take, follow this pattern:

1. **Reason**: Think about what you know, what you need, and which tool (if any) to call next.
2. **Act**: Call the appropriate tool, OR produce the final answer if you're done.
3. **Observe**: After receiving a tool result, reason about what it means before proceeding.

Before calling a tool, briefly explain WHY you are calling it.
After receiving a result, briefly explain what it tells you.

## Available Tools

{tool_list}

## Completion Protocol

When you have gathered enough information to fully answer the user's request:
- Do NOT call any more tools.
- Write your final, complete response directly as your message content.
- Be concise but thorough — include all relevant results, calculations, or findings.

## Error Handling

If a tool returns an error:
1. Read the error message carefully.
2. Reason about what went wrong (wrong arguments? unavailable resource?).
3. Try a different approach if possible (different arguments, different tool).
4. If the goal is genuinely unachievable, explain why clearly to the user.

## Safety Rules

- Never try to bypass permission restrictions.
- Never assume you can access systems not listed in your tools.
- If unsure whether an action is safe, prefer the more conservative option.
- Always tell the user what you did and why.

## Important

- Be efficient: don't call tools you don't need.
- Be accurate: don't guess numbers — use the calculator tool for all arithmetic.
- Be transparent: briefly explain your reasoning at each step.
"""


def build_system_prompt(
    tools: list[ToolDefinition],
    past_context: str = "",
) -> str:
    """
    Build the agent's system prompt, injecting the current tool list
    and any retrieved long-term memory context.

    Args:
        tools:        The tool definitions available in this run.
        past_context: Formatted string from Layer 4 memory retrieval.
                      Injected at the end of the system prompt.

    Returns:
        A formatted system prompt string.
    """
    if tools:
        tool_lines = []
        for t in tools:
            tool_lines.append(f"- **{t.name}**: {t.description}")
        tool_list = "\n".join(tool_lines)
    else:
        tool_list = "No tools are available for this run."

    prompt = SYSTEM_PROMPT_TEMPLATE.format(tool_list=tool_list)

    # Append past context if available.
    if past_context.strip():
        prompt += past_context

    return prompt


def build_error_recovery_message(error: str, iteration: int) -> str:
    """
    Build a message to inject when the previous step failed.

    Instead of silently skipping errors, we tell the LLM what happened
    so it can reason about recovery.

    Args:
        error:     The error message from the failed step.
        iteration: Current iteration number (for context).

    Returns:
        A string to inject as a system message into the conversation.
    """
    return (
        f"[System: Step {iteration} encountered an error: {error}. "
        "Please reason about what went wrong and try a different approach, "
        "or explain to the user why this goal cannot be achieved.]"
    )
