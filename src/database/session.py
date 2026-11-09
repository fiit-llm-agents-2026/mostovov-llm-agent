import logging
import os
from functools import lru_cache
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from dotenv import load_dotenv

logger = logging.getLogger("app.database")


def create_database_engine(database_url: str | None = None) -> Engine:
    """Create an engine using an explicit URL or DATABASE_URL."""
    load_dotenv()
    url = database_url or os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/postgres",
    )
    if not url:
        raise RuntimeError("DATABASE_URL is not configured")

    options = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        options["connect_args"] = {"check_same_thread": False}

    logger.info("Creating database engine")
    return create_engine(url, **options)


@lru_cache(maxsize=1)
def get_default_session_factory() -> sessionmaker[Session]:
    return create_session_factory(create_database_engine())


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_session(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Yield a session and reliably roll back failed transactions."""
    session = factory()
    try:
        yield session
    except Exception:
        session.rollback()
        logger.exception("Database transaction failed")
        raise
    finally:
        session.close()


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Run one unit of work and commit only after it succeeds."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        logger.exception("Database unit of work failed")
        raise
    finally:
        session.close()
