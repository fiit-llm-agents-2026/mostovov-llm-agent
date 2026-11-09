# Database setup

The task and calendar services use SQLAlchemy 2 with PostgreSQL. Alembic owns
schema changes. For isolated tests, SQLite is used so PostgreSQL does not need
to be running.

1. Install the database dependencies:

   ```bash
   uv pip install -r requirements.txt
   ```

2. Set `DATABASE_URL` in `.env`. The example value connects to the PostgreSQL
   service in the current Compose setup:

   ```dotenv
   DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/postgres
   ```

3. Start PostgreSQL:

   ```bash
   docker compose up -d postgres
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

   `main.py` passes its configured `user_id` through LangGraph runtime to every
   task and calendar tool. Langfuse stays enabled when its credentials are
   configured; the database tools use the PostgreSQL URL from `.env`.

Services accept a SQLAlchemy `sessionmaker` and a `user_id`. Each query is
scoped to that user, and writes commit or roll back as one unit of work. Tools
use `local` only if a caller does not provide a `user_id` in LangGraph config.
