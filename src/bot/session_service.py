import logging
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.database.session import session_scope
from src.bot.models import TelegramSession

logger = logging.getLogger("app.bot.sessions")


class TelegramSessionService:
    """Persist the active LangGraph thread for each Telegram private chat."""

    def __init__(self, session_factory: sessionmaker[Session]):
        self._session_factory = session_factory

    @staticmethod
    def _find(session: Session, telegram_user_id: int, telegram_chat_id: int) -> TelegramSession | None:
        return session.get(TelegramSession, (telegram_user_id, telegram_chat_id))

    def get_or_create(self, telegram_user_id: int, telegram_chat_id: int) -> str:
        with session_scope(self._session_factory) as session:
            record = self._find(session, telegram_user_id, telegram_chat_id)
            if record is None:
                record = TelegramSession(
                    telegram_user_id=telegram_user_id,
                    telegram_chat_id=telegram_chat_id,
                    thread_id=str(uuid4()),
                )
                session.add(record)
                session.flush()
            elif record.thread_id is None:
                record.thread_id = str(uuid4())
            return record.thread_id

    def start_new(self, telegram_user_id: int, telegram_chat_id: int) -> tuple[str, str | None]:
        """Start a new chat and return its thread ID and previous thread ID."""
        with session_scope(self._session_factory) as session:
            record = self._find(session, telegram_user_id, telegram_chat_id)
            previous_thread_id = record.thread_id if record else None
            new_thread_id = str(uuid4())
            if record is None:
                session.add(TelegramSession(
                    telegram_user_id=telegram_user_id,
                    telegram_chat_id=telegram_chat_id,
                    thread_id=new_thread_id,
                ))
            else:
                record.thread_id = new_thread_id
            return new_thread_id, previous_thread_id

    def end(self, telegram_user_id: int, telegram_chat_id: int) -> str | None:
        with session_scope(self._session_factory) as session:
            record = self._find(session, telegram_user_id, telegram_chat_id)
            if record is None:
                return None
            previous_thread_id = record.thread_id
            record.thread_id = None
            return previous_thread_id
