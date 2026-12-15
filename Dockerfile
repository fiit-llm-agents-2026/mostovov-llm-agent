FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.10.3 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN groupadd --system --gid 10001 agent \
    && useradd --no-log-init --system --uid 10001 --gid agent --home-dir /app agent \
    && mkdir -p /app/data \
    && chown -R agent:agent /app

WORKDIR /app

USER agent

COPY --chown=agent:agent pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=agent:agent alembic.ini ./alembic.ini
COPY --chown=agent:agent migrations ./migrations
COPY --chown=agent:agent src ./src

ENV AGENT_MEMORY_DB_PATH=/app/data/agent_memory.db
ENV PATH="/app/.venv/bin:$PATH"

CMD ["python", "-m", "src.bot", "--mode", "polling"]
