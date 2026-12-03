FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first (better layer caching), then the project itself.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Non-root user. data/ is a bind mount (fact card + SQLite); the host directory must be writable by uid 1000.
RUN useradd --uid 1000 --create-home app && mkdir -p /app/data && chown app:app /app/data
USER app

EXPOSE 8000

# One worker on purpose (1 GB RAM, in-process rate limiters). Proxy headers are NOT handled by uvicorn:
# the app resolves the client IP itself from X-Forwarded-For, and only when the peer is in TRUSTED_PROXIES.
# No access log: its lines would contain client IPs and claim tokens (the app stores only a salted IP hash).
CMD ["uvicorn", "candidate_agent.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-proxy-headers", "--no-access-log"]
