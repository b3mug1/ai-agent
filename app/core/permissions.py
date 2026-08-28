"""
core/permissions.py — Permission Layer
=========================================

Provides utility functions for permission checking that can be used by
both the tool registry and future UI/confirmation flows.

Permissions are classified in tools/base.py (ToolPermission enum).
This module provides the POLICY that determines what to do with those classifications.

Future: This module will also implement the "user confirmation" flow for
DANGEROUS tools when they are enabled — the API will return a 202 Accepted
with a confirmation token, and the client must POST back to confirm.
"""

from app.core.config import get_settings
from app.core.logging import get_logger
from app.tools.base import ToolPermission

log = get_logger(__name__)


def is_tool_allowed(permission: ToolPermission) -> bool:
    """
    Check whether a tool with the given permission level can be executed
    in the current configuration.

    Args:
        permission: The tool's permission classification.

    Returns:
        True if execution is allowed, False if it should be blocked.
    """
    settings = get_settings()

    if permission == ToolPermission.SAFE:
        return True

    if permission == ToolPermission.RESTRICTED:
        # RESTRICTED tools are allowed by default.
        # In the future, this could be per-user or per-session.
        return True

    if permission == ToolPermission.DANGEROUS:
        if not settings.agent_enable_dangerous_tools:
            log.warning(
                "dangerous_tool_blocked",
                reason="AGENT_ENABLE_DANGEROUS_TOOLS is false",
            )
            return False
        log.warning("dangerous_tool_allowed", reason="AGENT_ENABLE_DANGEROUS_TOOLS=true")
        return True

    return False


def describe_permission(permission: ToolPermission) -> str:
    """Return a human-readable description of a permission level."""
    descriptions = {
        ToolPermission.SAFE: "Safe — no side effects, always allowed.",
        ToolPermission.RESTRICTED: "Restricted — has side effects but limited scope.",
        ToolPermission.DANGEROUS: "Dangerous — irreversible operations. Requires explicit opt-in.",
    }
    return descriptions.get(permission, "Unknown permission level.")
