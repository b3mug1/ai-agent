"""
tests/conftest.py — Shared Test Fixtures and Environment Setup
===============================================================

This file is automatically loaded by pytest before any tests run.
It sets up test-specific environment variables and shared fixtures.

Key responsibilities:
  1. Set OPENAI_API_KEY to a dummy value so Settings() doesn't fail in tests.
     Tests that use the real LLM are integration/e2e tests that should be skipped
     in CI unless a real key is provided.
  2. Clear the settings LRU cache between tests so env var changes take effect.
"""

import os

import pytest

# ── Set test environment variables BEFORE any app imports ─────────────────────
# This must happen before Settings() is ever called (which happens at import time
# when modules call get_settings() at module level).
os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder-not-real")
os.environ.setdefault("APP_ENV", "development")
os.environ.setdefault("AGENT_MAX_ITERATIONS", "20")
os.environ.setdefault("AGENT_TIMEOUT", "300")
os.environ.setdefault("AGENT_ENABLE_DANGEROUS_TOOLS", "false")
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """
    Clear the get_settings() LRU cache before each test.

    This ensures that if a test changes environment variables, the next
    test starts with fresh settings rather than the cached ones.
    """
    from app.core.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
