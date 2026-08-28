# ── Stage 1: Build dependencies ──────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /app

# Install build tools needed for some packages (asyncpg builds from source).
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy only pyproject.toml first to leverage Docker layer caching.
# If the code changes but dependencies don't, this layer is reused.
COPY pyproject.toml ./

# Install dependencies into a separate directory so we can copy them to
# the final stage without build tools.
RUN pip install --upgrade pip wheel setuptools && \
    pip install --no-cache-dir --prefix=/install ".[dev]" || \
    pip install --no-cache-dir --prefix=/install .


# ── Stage 2: Runtime image ────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

# Runtime-only system deps.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder stage.
COPY --from=builder /install /usr/local

# Copy application source.
COPY app/ ./app/

# Non-root user for security.
RUN useradd --create-home --shell /bin/bash agent
USER agent

# Expose the FastAPI port.
EXPOSE 8000

# Health check: the agent's own /health endpoint.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/agent/health || exit 1

# Start the application.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--log-config", "null"]
