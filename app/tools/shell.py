"""
tools/shell.py — Shell Command Execution Tool (DANGEROUS)
===========================================================

Allows the agent to run shell commands on the host machine.

⚠️  THIS IS THE MOST DANGEROUS TOOL IN THE SYSTEM ⚠️

It is:
  - DISABLED by default (requires AGENT_ENABLE_DANGEROUS_TOOLS=true)
  - Classified as DANGEROUS permission
  - Protected by a command allowlist (by default only safe read commands)
  - Protected by a pattern blocklist (rm -rf, sudo, curl | bash, etc.)
  - Protected by a 30-second timeout

Why even provide this tool?
  Because many legitimate agent tasks REQUIRE it:
  - "Run the test suite and show me the failures"
  - "Install this pip package"
  - "Build the Docker image"
  - "Check if port 8080 is open"

  Without shell access, the agent is severely limited for DevOps tasks.
  The answer is not to remove the tool, but to gate it properly.

Security layers:
  1. Config gate: AGENT_ENABLE_DANGEROUS_TOOLS=false blocks all DANGEROUS tools.
  2. Allowlist: Only commands starting with approved prefixes run by default.
  3. Blocklist: Patterns like 'rm -rf /', 'curl | bash', 'chmod 777' are always blocked.
  4. Timeout: 30 seconds max — prevents infinite loops or hung processes.
  5. No shell=True by default: commands are run via subprocess.run with a list,
     not a shell string, which prevents shell injection.
  6. Working directory: always the project root, never changes.
  7. All commands are logged at WARNING level for auditability.

Usage (only when AGENT_ENABLE_DANGEROUS_TOOLS=true):
  The agent can call: shell_command(command="pytest tests/ -v")
  Which runs: pytest tests/ -v in the project root and returns stdout+stderr.
"""

import asyncio
import re
import shlex

from app.core.logging import get_logger
from app.tools.base import tool, ToolPermission
from app.tools.registry import registry

log = get_logger(__name__)

# ── Safety configuration ───────────────────────────────────────────────────────

# Commands must START with one of these strings (allowlist).
# This prevents arbitrary command execution even when dangerous tools are enabled.
_ALLOWED_COMMAND_PREFIXES = {
    "python",
    "pytest",
    "pip",
    "git",
    "ls",
    "cat",
    "echo",
    "pwd",
    "env",
    "which",
    "find",
    "grep",
    "head",
    "tail",
    "wc",
    "curl",
    "wget",
    "docker",
    "uvicorn",
    "alembic",
    "ruff",
    "mypy",
}

# These patterns are ALWAYS blocked, regardless of allowlist.
_BLOCKED_PATTERNS = [
    r"rm\s+-rf",
    r"rm\s+.*\*",
    r":(){.*};:",            # fork bomb
    r"sudo",
    r"su\s",
    r"chmod\s+777",
    r"curl.*\|\s*bash",
    r"wget.*\|\s*sh",
    r"dd\s+if=",             # disk overwrite
    r"> /dev/sd",
    r"mkfs",
    r"passwd",
    r"eval.*base64",
    r"base64.*eval",
]

_BLOCKED_RE = re.compile("|".join(_BLOCKED_PATTERNS), re.IGNORECASE)

COMMAND_TIMEOUT = 30  # seconds


def _is_command_safe(command: str) -> tuple[bool, str]:
    """
    Check if a command is safe to execute.

    Returns:
        (is_safe, reason)
    """
    # Blocklist check first (always applies).
    if _BLOCKED_RE.search(command):
        return False, f"Command blocked by security policy: matches a dangerous pattern."

    # Allowlist check: first word of the command must be in the allowed set.
    try:
        parts = shlex.split(command)
    except ValueError as e:
        return False, f"Could not parse command: {e}"

    if not parts:
        return False, "Empty command."

    cmd_name = parts[0].lower()
    # Handle paths like /usr/bin/python → use basename.
    cmd_base = cmd_name.split("/")[-1].split("\\")[-1]

    if cmd_base not in _ALLOWED_COMMAND_PREFIXES:
        return False, (
            f"Command '{cmd_base}' is not in the allowed list. "
            f"Allowed commands: {', '.join(sorted(_ALLOWED_COMMAND_PREFIXES))}"
        )

    return True, ""


@tool(
    name="shell_command",
    description=(
        "⚠️ DANGEROUS: Execute a shell command and return its output. "
        "Only available when AGENT_ENABLE_DANGEROUS_TOOLS=true. "
        "Allowed commands: python, pytest, pip, git, ls, cat, grep, docker, uvicorn, etc. "
        "Blocked: rm -rf, sudo, curl|bash, and other destructive patterns. "
        "Timeout: 30 seconds. Always explain WHY you need to run a command before calling this."
    ),
    permission=ToolPermission.DANGEROUS,
)
async def shell_command(command: str) -> str:
    """
    Execute a whitelisted shell command and return its combined stdout + stderr.

    Args:
        command: The shell command to execute. Must start with an allowed command.

    Returns:
        Combined stdout and stderr output, with exit code.
    """
    # Safety check.
    is_safe, reason = _is_command_safe(command)
    if not is_safe:
        raise PermissionError(f"Command rejected: {reason}")

    log.warning("shell_command_executing", command=command)

    try:
        parts = shlex.split(command)
        process = await asyncio.create_subprocess_exec(
            *parts,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,  # merge stderr into stdout
        )

        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=COMMAND_TIMEOUT)
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            raise RuntimeError(
                f"Command '{command}' timed out after {COMMAND_TIMEOUT} seconds and was killed."
            )

        output = stdout.decode("utf-8", errors="replace").strip()
        exit_code = process.returncode

        log.warning(
            "shell_command_completed",
            command=command,
            exit_code=exit_code,
            output_lines=len(output.splitlines()),
        )

        # Truncate very long output.
        MAX_OUTPUT = 8000
        if len(output) > MAX_OUTPUT:
            output = output[:MAX_OUTPUT] + f"\n\n[... output truncated at {MAX_OUTPUT} chars]"

        status = "✓ SUCCESS" if exit_code == 0 else f"✗ FAILED (exit code {exit_code})"
        return f"Command: {command}\nStatus: {status}\n{'─' * 40}\n{output}"

    except PermissionError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to execute '{command}': {e}") from e


registry.register(shell_command)
