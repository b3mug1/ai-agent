"""
tools/registry.py — Tool Registry
====================================

The registry is the agent loop's single source of truth for available tools.
It answers two questions on every iteration:
  1. "What tools can I offer the LLM?" → returns ToolDefinition list
  2. "The LLM wants to call tool X — do it" → executes and returns ToolResult

Design choices:
  - Singleton pattern (module-level instance) — avoids passing the registry
    around as a dependency; imported wherever needed.
  - Lazy registration — tools register themselves by being imported. The
    agent runner imports all tool modules at startup.
  - Permission-aware execution — the registry refuses to execute tools above
    the allowed permission level without checking config.

How registration works:
    # In tools/calculator.py:
    @tool(permission=ToolPermission.SAFE)
    async def calculator(expression: str) -> float: ...

    # The @tool decorator returns a BaseTool.
    # We then call registry.register(calculator) in the same file.
    # When the agent runner imports tools/calculator.py, registration happens.
"""

from app.core.config import get_settings
from app.core.logging import get_logger
from app.llm.schemas import ToolDefinition
from app.tools.base import BaseTool, ToolPermission, ToolResult

log = get_logger(__name__)


class ToolRegistry:
    """
    Central registry of all available agent tools.

    Lifecycle:
      1. At startup, tool modules are imported → each calls registry.register().
      2. AgentRunner calls registry.get_definitions() to get tool specs for LLM.
      3. AgentLoop calls registry.execute() when the LLM requests a tool call.
    """

    def __init__(self) -> None:
        # Internal store: tool_name → BaseTool
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> BaseTool:
        """
        Add a tool to the registry.

        Called automatically at import time by each tool module.
        Returns the tool unchanged so it can be used as a function call
        in tests or CLI scripts.

        Args:
            tool: A BaseTool instance (created by the @tool decorator).

        Returns:
            The same BaseTool (pass-through for convenience).

        Raises:
            ValueError: If a tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered. "
                "Use a unique name for each tool."
            )
        self._tools[tool.name] = tool
        log.info("tool_registered", tool=tool.name, permission=tool.permission)
        return tool

    def get(self, name: str) -> BaseTool | None:
        """Retrieve a tool by name. Returns None if not found."""
        return self._tools.get(name)

    def get_definitions(
        self,
        max_permission: ToolPermission = ToolPermission.RESTRICTED,
    ) -> list[ToolDefinition]:
        """
        Return ToolDefinition objects for all tools up to max_permission.

        This is what we send to the LLM so it knows what tools are available.

        Args:
            max_permission: The highest permission level to include.
                SAFE → only safe tools
                RESTRICTED → safe + restricted tools
                DANGEROUS → all tools (only when explicitly enabled)

        Returns:
            List of ToolDefinition objects, sorted by name for deterministic output.
        """
        settings = get_settings()

        # Determine the allowed permission levels.
        permission_order = [ToolPermission.SAFE, ToolPermission.RESTRICTED, ToolPermission.DANGEROUS]
        max_idx = permission_order.index(max_permission)

        # If dangerous tools are globally disabled (the default), cap at RESTRICTED.
        if not settings.agent_enable_dangerous_tools:
            max_idx = min(max_idx, permission_order.index(ToolPermission.RESTRICTED))

        allowed = set(permission_order[: max_idx + 1])

        return sorted(
            [t.definition for t in self._tools.values() if t.permission in allowed],
            key=lambda d: d.name,
        )

    async def execute(
        self,
        tool_name: str,
        tool_call_id: str,
        arguments: str,
        max_permission: ToolPermission = ToolPermission.RESTRICTED,
    ) -> ToolResult:
        """
        Execute a tool by name and return the result.

        This is the only public execution path — the agent loop ALWAYS goes
        through here, never calls BaseTool.execute() directly.

        Args:
            tool_name:      The name of the tool to call.
            tool_call_id:   The ID from the LLM's tool call.
            arguments:      JSON-encoded argument string from the LLM.
            max_permission: Refuse tools above this level.

        Returns:
            ToolResult — always, even if the tool doesn't exist or is forbidden.
        """
        tool = self._tools.get(tool_name)

        # Tool not found.
        if tool is None:
            log.warning("tool_not_found", tool=tool_name, available=list(self._tools.keys()))
            return ToolResult.fail(
                tool_name,
                tool_call_id,
                f"Tool '{tool_name}' does not exist. Available tools: {list(self._tools.keys())}",
            )

        # Permission check.
        settings = get_settings()
        permission_order = [ToolPermission.SAFE, ToolPermission.RESTRICTED, ToolPermission.DANGEROUS]
        tool_idx = permission_order.index(tool.permission)
        max_idx = permission_order.index(max_permission)

        if not settings.agent_enable_dangerous_tools and tool.permission == ToolPermission.DANGEROUS:
            return ToolResult.fail(
                tool_name,
                tool_call_id,
                f"Tool '{tool_name}' requires DANGEROUS permission. "
                "Set AGENT_ENABLE_DANGEROUS_TOOLS=true to enable it.",
            )

        if tool_idx > max_idx:
            return ToolResult.fail(
                tool_name,
                tool_call_id,
                f"Tool '{tool_name}' has permission '{tool.permission}' "
                f"which exceeds the allowed level '{max_permission}'.",
            )

        # Execute.
        return await tool.execute(tool_call_id, arguments)

    def list_tools(self) -> list[dict[str, str]]:
        """
        Return a human-readable summary of all registered tools.

        Useful for debug endpoints and the agent's system prompt.
        """
        return [
            {
                "name": t.name,
                "permission": t.permission,
                "description": t.description[:80],
            }
            for t in sorted(self._tools.values(), key=lambda t: t.name)
        ]

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        names = list(self._tools.keys())
        return f"ToolRegistry({names})"


# ── Singleton instance ─────────────────────────────────────────────────────────
# This is the global registry. Import it from anywhere:
#   from app.tools.registry import registry
registry = ToolRegistry()
