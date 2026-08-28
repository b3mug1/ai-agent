"""
tools/filesystem.py — Filesystem Read Tool
============================================

Allows the agent to read files from the local filesystem.

Why only READ, not write?
  - Reading is reversible (no state change). RESTRICTED is appropriate.
  - Writing creates side effects and can corrupt data. That requires DANGEROUS
    permission and would need explicit user confirmation.
  - Start with the minimum capability needed. Extend later.

Security measures:
  1. Path traversal prevention: resolve the path and check it stays within
     the allowed root directory. `../../../../etc/passwd` is blocked.
  2. Allowed root: configurable via FILESYSTEM_ROOT env var (default: current dir).
  3. Filename filtering: blocks access to known sensitive files (.env, id_rsa, etc.)
  4. Size limit: files larger than 50KB are truncated to avoid filling the context window.
  5. Binary detection: we skip binary files (images, executables).

Example agent interactions:
  - "Read the README.md and summarise it"
  - "What does config.py say about the database URL?"
  - "List all Python files in the app/ directory"

Permission: RESTRICTED
  - Read-only, but can expose sensitive files if not properly sandboxed.
  - The ALLOWED_EXTENSIONS list and path checks are the main defences.
"""

import os
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import get_logger
from app.tools.base import tool, ToolPermission
from app.tools.registry import registry

log = get_logger(__name__)

# ── Safety configuration ───────────────────────────────────────────────────────

# Only these file extensions are readable (whitelist approach — safer than blacklist).
ALLOWED_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".json", ".yaml", ".yml",
    ".toml", ".cfg", ".ini", ".html", ".css", ".csv", ".xml",
    ".sh", ".bash", ".dockerfile", ".sql", ".rst", ".log",
}

# Files that are blocked even if they have an allowed extension.
BLOCKED_FILENAMES = {
    ".env", ".env.local", ".env.production", ".env.secret",
    "id_rsa", "id_rsa.pub", "id_ed25519",
    "secrets.yaml", "secrets.json", "credentials.json",
}

# Maximum file size to read (bytes). Larger files are truncated.
MAX_FILE_SIZE = 50_000  # 50KB


def _get_filesystem_root() -> Path:
    """
    Get the allowed root directory for filesystem operations.

    Defaults to the current working directory.
    Can be overridden by the FILESYSTEM_ROOT environment variable.
    """
    root_str = os.environ.get("FILESYSTEM_ROOT", ".")
    return Path(root_str).resolve()


def _is_safe_path(path: Path) -> tuple[bool, str]:
    """
    Check if a path is safe to read.

    Returns:
        (is_safe, reason) — if not safe, reason explains why.
    """
    root = _get_filesystem_root()

    # Resolve to absolute path (handles .., symlinks, etc.)
    try:
        resolved = path.resolve()
    except Exception as e:
        return False, f"Could not resolve path: {e}"

    # Path traversal check: resolved path must be within the allowed root.
    try:
        resolved.relative_to(root)
    except ValueError:
        return False, (
            f"Path '{path}' is outside the allowed root '{root}'. "
            "Only files within the current working directory are accessible."
        )

    # Blocked filename check.
    if resolved.name.lower() in BLOCKED_FILENAMES:
        return False, f"File '{resolved.name}' is blocked for security reasons."

    # Extension check.
    ext = resolved.suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        return False, (
            f"File extension '{ext}' is not in the allowed list. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    return True, ""


@tool(
    name="read_file",
    description=(
        "Read the contents of a file from the local filesystem. "
        "Only text files with common extensions (.py, .md, .json, .yaml, etc.) are readable. "
        "Files larger than 50KB are truncated. "
        "Cannot read .env files, private keys, or files outside the project directory."
    ),
    permission=ToolPermission.RESTRICTED,
)
async def read_file(path: str) -> str:
    """
    Read and return the contents of a text file.

    Args:
        path: Relative or absolute path to the file. Must be within the project directory.

    Returns:
        File contents as a string, with metadata header.
    """
    file_path = Path(path)

    # Safety check.
    is_safe, reason = _is_safe_path(file_path)
    if not is_safe:
        raise PermissionError(reason)

    resolved = file_path.resolve()

    # Existence check.
    if not resolved.exists():
        raise FileNotFoundError(f"File not found: '{path}'")

    if not resolved.is_file():
        raise ValueError(f"'{path}' is a directory, not a file. Use list_directory instead.")

    # Size check.
    file_size = resolved.stat().st_size
    truncated = file_size > MAX_FILE_SIZE

    # Read the file.
    try:
        content = resolved.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        raise RuntimeError(f"Could not read '{path}': {e}") from e

    if truncated:
        content = content[:MAX_FILE_SIZE]
        truncation_note = f"\n\n[... file truncated at {MAX_FILE_SIZE} bytes. Total size: {file_size} bytes]"
    else:
        truncation_note = ""

    return (
        f"File: {resolved}\n"
        f"Size: {file_size} bytes\n"
        f"{'─' * 40}\n"
        f"{content}{truncation_note}"
    )


@tool(
    name="list_directory",
    description=(
        "List the files and subdirectories in a directory. "
        "Returns a tree view with file sizes. "
        "Only shows the immediate contents (not recursive)."
    ),
    permission=ToolPermission.RESTRICTED,
)
async def list_directory(path: str = ".") -> str:
    """
    List the contents of a directory.

    Args:
        path: Path to the directory to list. Defaults to current directory.

    Returns:
        A formatted directory listing with file sizes.
    """
    dir_path = Path(path)

    # Safety check.
    is_safe, reason = _is_safe_path(dir_path)
    if not is_safe:
        raise PermissionError(reason)

    resolved = dir_path.resolve()

    if not resolved.exists():
        raise FileNotFoundError(f"Directory not found: '{path}'")

    if not resolved.is_dir():
        raise ValueError(f"'{path}' is a file, not a directory.")

    entries: list[str] = []
    try:
        items = sorted(resolved.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        for item in items:
            if item.is_dir():
                entries.append(f"📁 {item.name}/")
            else:
                size_kb = item.stat().st_size / 1024
                entries.append(f"📄 {item.name}  ({size_kb:.1f} KB)")
    except PermissionError as e:
        raise PermissionError(f"Cannot list directory '{path}': {e}") from e

    if not entries:
        entries = ["(empty directory)"]

    return (
        f"Directory: {resolved}\n"
        f"{'─' * 40}\n"
        + "\n".join(entries)
    )


registry.register(read_file)
registry.register(list_directory)
