"""
core/logging.py — Structured Logging Setup
===========================================

We use `structlog` instead of the standard `logging` module because:
  1. Structured JSON output — every log line is machine-parseable.
  2. Context binding — we can attach request_id / session_id to ALL log lines
     in a request without passing a logger around everywhere.
  3. Rich console rendering — beautiful coloured output in development mode.

Usage:
    from app.core.logging import get_logger
    log = get_logger(__name__)

    log.info("tool_executed", tool="calculator", result=42, duration_ms=12)

The call above emits either:
  • console mode: timestamp | INFO | tool_executed tool=calculator result=42
  • json mode:    {"event": "tool_executed", "tool": "calculator", "result": 42, ...}
"""

import logging
import sys
from typing import Any

import structlog
from structlog.types import EventDict, WrappedLogger

from app.core.config import get_settings


def _add_app_context(
    logger: WrappedLogger,  # noqa: ARG001
    method_name: str,       # noqa: ARG001
    event_dict: EventDict,
) -> EventDict:
    """
    Processor: inject app-level metadata into every log record.

    structlog processors are functions that receive the event dict and return
    a (possibly modified) dict. They run in a pipeline before rendering.
    """
    settings = get_settings()
    event_dict["env"] = settings.app_env
    return event_dict


def setup_logging() -> None:
    """
    Configure structlog and the standard library `logging` module so that:
      - Our own structlog calls are processed through the pipeline below.
      - Third-party libraries (uvicorn, sqlalchemy…) that use stdlib `logging`
        are also captured and formatted consistently.

    Call this ONCE at application startup (in main.py).
    """
    settings = get_settings()
    log_level = getattr(logging, settings.log_level)

    # ── Shared processors (always applied, regardless of output format) ───────
    shared_processors: list[Any] = [
        # Add log level name ("info", "warning", …) to the event dict.
        structlog.stdlib.add_log_level,
        # Add a UTC ISO-8601 timestamp.
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        # Propagate context variables set via structlog.contextvars.bind_contextvars()
        # This is what allows us to attach session_id once per request.
        structlog.contextvars.merge_contextvars,
        # Our custom processor that adds env name.
        _add_app_context,
        # Render exception info into the event dict.
        structlog.processors.format_exc_info,
    ]

    if settings.log_format == "json":
        # ── JSON renderer (production) ─────────────────────────────────────────
        # Outputs one JSON object per line. Compatible with Datadog, Grafana Loki,
        # CloudWatch, etc.
        renderer: Any = structlog.processors.JSONRenderer()
    else:
        # ── Console renderer (development) ────────────────────────────────────
        # Outputs coloured, human-readable lines with key=value pairs.
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    # Configure structlog itself.
    structlog.configure(
        processors=shared_processors + [
            # Bridge between structlog and stdlib logging so stdlib calls go
            # through our pipeline too.
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,  # performance: cache per-module loggers
    )

    # Configure stdlib logging to use our structlog formatter.
    formatter = structlog.stdlib.ProcessorFormatter(
        # These processors run only on stdlib log records (from third-party libs).
        foreign_pre_chain=shared_processors,
        processor=renderer,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(log_level)

    # Reduce noise from verbose third-party loggers.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Return a named structlog logger.

    Always prefer this over logging.getLogger() so every log line
    goes through our structured pipeline.

    Args:
        name: Usually __name__ of the calling module.

    Returns:
        A BoundLogger that supports .info(), .debug(), .warning(), .error()
        with arbitrary keyword arguments as structured fields.
    """
    return structlog.get_logger(name)
