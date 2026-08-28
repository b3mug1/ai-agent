"""
tools/base.py — Tool Abstraction Layer
========================================

This module provides the `@tool` decorator that turns a regular Python async
function into a fully-featured agent tool with:
  - Automatic JSON Schema generation (from type hints + docstrings)
  - Permission classification (safe / restricted / dangerous)
  - Input validation via Pydantic
  - Execution with error handling and structured result types

Why a decorator pattern?
  - Minimal boilerplate: define a tool as a normal function, add one decorator.
  - Type safety: the schema is generated from real Python types, not hand-written JSON.
  - Discovery: the registry can collect all decorated tools automatically.

How the schema generation works:
  We inspect the function's type hints using `inspect` and Python's `typing` module,
  then build a JSON Schema object that matches what OpenAI's tool_choice API expects.
  This means `calculator(expression: str) -> float` automatically becomes:
  {
    "type": "object",
    "properties": {"expression": {"type": "string", "description": "..."}},
    "required": ["expression"]
  }
"""

import asyncio
import inspect
import json
from collections.abc import Callable, Coroutine
from enum import StrEnum
from typing import Any, get_type_hints

from pydantic import BaseModel

from app.core.logging import get_logger
from app.llm.schemas import ToolDefinition

log = get_logger(__name__)


# ── Permission classification ──────────────────────────────────────────────────

class ToolPermission(StrEnum):
    """
    Safety classification for tools.

    The permission layer uses these to decide whether to execute a tool
    automatically or require user confirmation.

    SAFE:       Pure computation, no side effects. Calculator, string ops, etc.
                Always executed without confirmation.

    RESTRICTED: Has side effects but scoped and reversible. HTTP GET requests,
                read-only DB queries. Executed automatically in most contexts,
                but can be disabled per-session.

    DANGEROUS:  Irreversible or high-impact. Shell commands, file deletion,
                DB writes. Require explicit user confirmation AND
                AGENT_ENABLE_DANGEROUS_TOOLS=true in config.
    """
    SAFE = "safe"
    RESTRICTED = "restricted"
    DANGEROUS = "dangerous"


# ── Tool result types ──────────────────────────────────────────────────────────

class ToolResult(BaseModel):
    """
    The normalised result of executing a tool.

    We always return a ToolResult, never raw values or raw exceptions.
    This makes the agent loop's error handling uniform.
    """
    # The tool that was called.
    tool_name: str
    # The call ID from the LLM (needed to build the tool result message).
    tool_call_id: str
    # Whether the tool ran successfully.
    success: bool
    # The output to feed back to the LLM. Always a string (LLMs consume text).
    output: str
    # Original Python error, if any (for logging — not sent to LLM).
    error: str | None = None

    @classmethod
    def ok(cls, tool_name: str, tool_call_id: str, output: Any) -> "ToolResult":
        """Convenience constructor for successful results."""
        return cls(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            success=True,
            output=str(output) if not isinstance(output, str) else output,
        )

    @classmethod
    def fail(cls, tool_name: str, tool_call_id: str, error: Exception | str) -> "ToolResult":
        """Convenience constructor for failed results."""
        error_str = str(error)
        return cls(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            success=False,
            # We include the error in the output so the LLM can reason about it
            # and decide whether to retry, use a different approach, or give up.
            output=f"Tool execution failed: {error_str}",
            error=error_str,
        )


# ── BaseTool ──────────────────────────────────────────────────────────────────

class BaseTool:
    """
    Wraps a Python function and exposes it as an agent tool.

    You don't instantiate this directly — the @tool decorator creates it.
    """

    def __init__(
        self,
        fn: Callable[..., Coroutine[Any, Any, Any]],
        name: str,
        description: str,
        permission: ToolPermission,
    ) -> None:
        self.fn = fn
        self.name = name
        self.description = description
        self.permission = permission
        # Generate the JSON Schema for this tool's parameters.
        self._schema = _build_json_schema(fn)

    @property
    def definition(self) -> ToolDefinition:
        """Return the ToolDefinition to send to the LLM."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self._schema,
        )

    async def execute(self, tool_call_id: str, arguments: str) -> ToolResult:
        """
        Parse arguments from JSON and call the underlying function.

        Args:
            tool_call_id: The ID from the LLM's tool call (for result routing).
            arguments:    JSON-encoded string of keyword arguments.

        Returns:
            ToolResult — always, even on error.
        """
        try:
            # OpenAI sends arguments as a JSON string, e.g. '{"expression": "2+2"}'
            kwargs = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError as e:
            return ToolResult.fail(self.name, tool_call_id, f"Invalid JSON arguments: {e}")

        try:
            log.info("tool_executing", tool=self.name, kwargs=kwargs)

            # Support both sync and async tool functions.
            if asyncio.iscoroutinefunction(self.fn):
                result = await self.fn(**kwargs)
            else:
                # Run sync functions in a thread pool to avoid blocking the event loop.
                result = await asyncio.to_thread(self.fn, **kwargs)

            log.info("tool_success", tool=self.name, result_preview=str(result)[:200])
            return ToolResult.ok(self.name, tool_call_id, result)

        except Exception as e:
            log.warning("tool_failed", tool=self.name, error=str(e))
            return ToolResult.fail(self.name, tool_call_id, e)


# ── @tool decorator ────────────────────────────────────────────────────────────

def tool(
    name: str | None = None,
    description: str | None = None,
    permission: ToolPermission = ToolPermission.SAFE,
) -> Callable[[Callable[..., Any]], BaseTool]:
    """
    Decorator that registers a function as an agent tool.

    Usage:
        @tool(description="Add two numbers together", permission=ToolPermission.SAFE)
        async def add(a: int, b: int) -> int:
            \"\"\"Add a and b.\"\"\"
            return a + b

    The resulting `add` object is a BaseTool, not a function.
    It has .definition (for sending to LLM) and .execute(tool_call_id, args).

    Args:
        name:        Tool name. Defaults to the function name.
        description: Description shown to the LLM. Defaults to the docstring.
        permission:  Safety classification. Defaults to SAFE.
    """
    def decorator(fn: Callable[..., Any]) -> BaseTool:
        tool_name = name or fn.__name__
        tool_description = description or (inspect.getdoc(fn) or "No description provided.")
        return BaseTool(
            fn=fn,
            name=tool_name,
            description=tool_description,
            permission=permission,
        )
    return decorator


# ── JSON Schema generation ─────────────────────────────────────────────────────

# Mapping from Python type annotations to JSON Schema type strings.
_PYTHON_TO_JSON_TYPE: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _build_json_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """
    Build a JSON Schema `parameters` object from a function's type hints.

    The schema is used by OpenAI to validate arguments before sending them to us.
    It also helps the model understand what each parameter expects.

    For a function:
        async def calculate(expression: str, precision: int = 2) -> float:

    This produces:
        {
          "type": "object",
          "properties": {
            "expression": {"type": "string", "description": ""},
            "precision":  {"type": "integer", "description": ""}
          },
          "required": ["expression"]
        }

    Parameters with defaults are NOT in `required` (they're optional for the LLM).
    """
    hints = get_type_hints(fn)
    sig = inspect.signature(fn)

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []

    # Parse the docstring for per-parameter descriptions (Google style).
    param_docs = _parse_param_docs(inspect.getdoc(fn) or "")

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls", "return"):
            continue

        annotation = hints.get(param_name, str)
        json_type = _python_type_to_json(annotation)

        properties[param_name] = {
            "type": json_type,
            "description": param_docs.get(param_name, ""),
        }

        # A parameter without a default is required.
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def _python_type_to_json(annotation: Any) -> str:
    """Map a Python type annotation to its JSON Schema type string."""
    # Handle Optional[X] = Union[X, None]
    origin = getattr(annotation, "__origin__", None)
    if origin is type(None):
        return "null"

    # Check direct mapping.
    if annotation in _PYTHON_TO_JSON_TYPE:
        return _PYTHON_TO_JSON_TYPE[annotation]

    # Default to string for unknown types (safe fallback).
    return "string"


def _parse_param_docs(docstring: str) -> dict[str, str]:
    """
    Parse Google-style docstring Args section for per-parameter descriptions.

    Example docstring:
        Calculate the result of a math expression.

        Args:
            expression: A valid Python math expression string.
            precision: Number of decimal places in the result.

    Returns:
        {"expression": "A valid Python math expression string.", "precision": "..."}
    """
    param_docs: dict[str, str] = {}
    in_args = False

    for line in docstring.splitlines():
        stripped = line.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            continue
        if in_args:
            if stripped and not stripped.startswith(" ") and stripped.endswith(":"):
                # New section (Returns:, Raises:, etc.) — stop parsing.
                if not stripped[0].islower():
                    break
            # Match "param_name: description"
            if ":" in stripped:
                parts = stripped.split(":", 1)
                param_name = parts[0].strip()
                description = parts[1].strip()
                if param_name.isidentifier():
                    param_docs[param_name] = description

    return param_docs
