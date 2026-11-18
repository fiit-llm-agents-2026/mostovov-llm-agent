# Database setup

The task and calendar services use SQLAlchemy 2 with PostgreSQL. Alembic owns
schema changes. For isolated tests, SQLite is used so PostgreSQL does not need
to be running.

1. Install the database dependencies:

   ```bash
   uv pip install -r requirements.txt
   ```

2. Set `DATABASE_URL` in `.env`. This is the Python agent's SQLAlchemy URL; it
   connects to the dedicated agent database on host port 5434:

   ```dotenv
   DATABASE_URL=postgresql+psycopg://llm_agent:local-agent-only@localhost:5434/llm_agent
   ```

3. Start PostgreSQL:

   ```bash
   docker compose -f docker-compose.agent.yml up -d agent-postgres
   ```

   `src/main.py` applies pending Alembic migrations automatically on startup.
   To migrate manually instead, run `uv run alembic upgrade head`.

4. Run the initial service checks:

   ```bash
   uv run pytest
   ```

5. Start the local agent from the repository root after installing the
   dependencies listed in `README.md`:

   ```bash
   uv run python -m src.main
   ```

   In Rider, open `src/main.py` and create a Python run configuration with the
   project root as the working directory. Load environment variables from
   `.env`, then start `agent-postgres` and Langfuse using the commands below.

   `main.py` passes its configured `user_id` through LangGraph runtime to every
   task and calendar tool. Langfuse stays enabled when its credentials are
   configured; the database tools use the PostgreSQL URL from `.env`.

Services accept a SQLAlchemy `sessionmaker` and a `user_id`. Each query is
scoped to that user, and writes commit or roll back as one unit of work. Tools
use `local` only if a caller does not provide a `user_id` in LangGraph config.

## Start Langfuse for local experiments

Langfuse uses its own PostgreSQL service on port 5432. Its Prisma connection
URL is configured inside `docker-compose.yml`, independently from the agent's
SQLAlchemy `DATABASE_URL`.

```bash
docker compose up -d
docker compose -f docker-compose.agent.yml up -d agent-postgres
```

Open <http://localhost:3000>. The initial user and project credentials are
configured by `docker-compose.override.yml` and the `LANGFUSE_*` values in
`.env`. Keep this stack running while launching `src/main.py` from Rider. The
agent sends traces to `LANGFUSE_HOST=http://localhost:3000`.

`src/main.py` prints a direct URL for each trace and a unique
`session-07-main-<id>` experiment tag. Use the URL to open the latest run
directly, or filter Tracing by the `session-07` tag. Telegram traces carry the
`telegram` tag and share a Langfuse session for each active chat; `/new`,
`/clear`, and `/end` create a new session on the next conversation.

To run the Telegram bot instead, follow [`telegram.md`](telegram.md). It uses
the same agent database and can run alongside Langfuse.

### If ClickHouse migrations are dirty

Langfuse v4 requires ClickHouse 25.12 or newer. If an earlier ClickHouse
version failed midway through a migration, switching the image alone leaves
the ClickHouse volume marked dirty. With a fresh local install that has no
traces to keep, stop the Langfuse stack and remove only its
`langfuse_clickhouse_data` volume in Docker Desktop, then start it again with
`docker compose up -d`. This reruns ClickHouse migrations from an empty
database. Keep the PostgreSQL and other Langfuse volumes if you want to retain
the initialized account and project.
