"""
main.py — FastAPI Application Entry Point
==========================================

This is the root of the application. It:
  1. Creates the FastAPI app with metadata (title, docs URL, etc.)
  2. Defines the lifespan context manager (startup + shutdown logic)
  3. Registers all API routers
  4. Sets up CORS and exception handlers

The Lifespan Pattern (why we use it instead of @app.on_event):
  FastAPI deprecated @app.on_event("startup") in favour of the `lifespan`
  context manager (asynccontextmanager). The lifespan approach is:
    - Cleaner: startup and shutdown in the same function
    - Guaranteed: shutdown always runs even if startup fails partway through
    - Type-safe: no string-based event names

Startup sequence:
  1. Configure structured logging
  2. Load settings (validates all env vars — fails fast if misconfigured)
  3. Import all tool modules → triggers self-registration in the registry
  4. Create the AgentRunner (initialises LLM client)
  5. Store runner + registry on app.state for dependency injection

Shutdown sequence:
  1. Close Redis connection pool
  2. Close DB connection pool (future)
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging


# ── Logging must be configured before any other imports that use it ────────────
setup_logging()
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifespan manager.

    Everything before `yield` runs at startup.
    Everything after `yield` runs at shutdown.
    """
    settings = get_settings()
    log.info("app_starting", env=settings.app_env, model=settings.openai_model)

    # ── Import tools (triggers self-registration) ──────────────────────────────
    # Each import runs module-level code that calls registry.register(tool).
    # This is the "import = register" pattern.
    # Add new tool modules here as you create them.
    import app.tools.calculator   # noqa: F401  (import for side effect)
    import app.tools.web_search   # noqa: F401
    import app.tools.http_request # noqa: F401
    import app.tools.filesystem   # noqa: F401  (registers read_file + list_directory)

    # Shell tool is only loaded when dangerous tools are explicitly enabled.
    if settings.agent_enable_dangerous_tools:
        import app.tools.shell    # noqa: F401
        log.warning("dangerous_tools_enabled", tool="shell_command")

    from app.tools.registry import registry
    log.info("tools_loaded", count=len(registry), tools=[t["name"] for t in registry.list_tools()])

    # ── Create the AgentRunner (wires LLM client + registry + memory) ─────────
    from app.agent.agent import AgentRunner
    runner = AgentRunner(registry=registry)

    # ── Store on app.state for dependency injection in routes ──────────────────
    app.state.runner = runner
    app.state.registry = registry

    log.info("app_ready", host=settings.app_host, port=settings.app_port)

    yield  # ← application is running here

    # ── Shutdown ───────────────────────────────────────────────────────────────
    log.info("app_shutting_down")
    # Close Redis connection if it was opened.
    # (The memory manager holds the connection; we access it via the runner.)
    if hasattr(runner._memory, "_redis") and runner._memory._redis:
        await runner._memory._redis.aclose()
        log.info("redis_closed")


# ── FastAPI app ────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """
    Application factory.

    Using a factory function (instead of module-level `app = FastAPI()`) makes
    it easy to create separate app instances for tests with different settings.
    """
    settings = get_settings()

    app = FastAPI(
        title="AI Agent API",
        description=(
            "Autonomous AI Agent built from scratch. "
            "Supports natural-language instructions, multi-step reasoning, "
            "and extensible tool use."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        # In production, disable docs to avoid exposing API schema publicly.
        # docs_url=None if settings.app_env == "production" else "/docs",
        lifespan=lifespan,
    )

    # ── CORS ───────────────────────────────────────────────────────────────────
    # In development: allow all origins. In production: restrict to your domain.
    origins = ["*"] if settings.app_env == "development" else ["https://yourdomain.com"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ────────────────────────────────────────────────────────────────
    from app.api.routes.agent import router as agent_router
    app.include_router(agent_router, prefix="/api/v1")

    return app


# ── Module-level app instance (used by uvicorn) ────────────────────────────────
app = create_app()


# ── Direct run support ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_debug,
        log_config=None,  # disable uvicorn's default logging — we handle it
    )
