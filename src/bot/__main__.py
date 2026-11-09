import logging
import os
import argparse
from urllib.parse import urlparse

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy.engine import make_url
from telegram import Update

from src.agent.runtime import close_runtime, create_graph
from src.bot.application import create_application
from src.database.migrations import upgrade_database
from src.database.session import get_default_session_factory

logger = logging.getLogger("app.bot.startup")


def _checkpoint_connection(database_url: str):
    connection_url = make_url(database_url).set(drivername="postgresql")
    return psycopg.connect(
        connection_url.render_as_string(hide_password=False),
        autocommit=True,
        row_factory=dict_row,
    )


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run the Telegram scheduling agent")
    parser.add_argument(
        "--mode",
        choices=("polling", "webhook"),
        default=os.getenv("BOT_MODE", "polling"),
        help="Telegram update transport",
    )
    mode = parser.parse_args().mode

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing from .env")

    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/postgres",
    )

    upgrade_database()
    get_default_session_factory()
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

    connection = _checkpoint_connection(database_url)
    try:
        checkpointer = PostgresSaver(connection)
        checkpointer.setup()
        graph = create_graph(use_summary=True, checkpointer=checkpointer)
        application = create_application(token, graph, checkpointer)
        if mode == "polling":
            application.run_polling(allowed_updates=Update.ALL_TYPES)
        else:
            webhook_url = os.getenv("TELEGRAM_WEBHOOK_URL", "").strip()
            webhook_secret = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
            webhook_path = os.getenv("TELEGRAM_WEBHOOK_PATH", "telegram/webhook").strip("/")
            parsed_webhook_url = urlparse(webhook_url)
            if parsed_webhook_url.scheme != "https" or not parsed_webhook_url.netloc:
                raise RuntimeError("TELEGRAM_WEBHOOK_URL must be a public https URL")
            if parsed_webhook_url.path.strip("/") != webhook_path:
                raise RuntimeError(
                    "The path in TELEGRAM_WEBHOOK_URL must match TELEGRAM_WEBHOOK_PATH"
                )
            if not webhook_secret:
                raise RuntimeError("TELEGRAM_WEBHOOK_SECRET is required in webhook mode")
            application.run_webhook(
                listen=os.getenv("TELEGRAM_WEBHOOK_LISTEN", "0.0.0.0"),
                port=int(os.getenv("TELEGRAM_WEBHOOK_PORT", "8080")),
                url_path=webhook_path,
                webhook_url=webhook_url,
                secret_token=webhook_secret,
                allowed_updates=Update.ALL_TYPES,
            )
    finally:
        connection.close()
        close_runtime()


if __name__ == "__main__":
    main()
