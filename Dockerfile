FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY alembic.ini ./alembic.ini
COPY migrations ./migrations
COPY src ./src

RUN groupadd --system --gid 10001 agent \
    && useradd --system --uid 10001 --gid agent --home-dir /app agent \
    && mkdir -p /app/data \
    && chown -R agent:agent /app

ENV AGENT_MEMORY_DB_PATH=/app/data/agent_memory.db
USER agent

CMD ["python", "-m", "src.bot", "--mode", "polling"]
