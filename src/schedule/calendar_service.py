import json
import logging
from datetime import date, time

from sqlalchemy.orm import Session, sessionmaker

from src.database.session import get_default_session_factory, session_scope
from src.schedule.models import CalendarEvent
from src.schedule.repositories import CalendarRepository

logger = logging.getLogger("app.schedule.calendar")


def _numeric_id(event_id: str) -> int:
    parts = event_id.strip().split("-", maxsplit=1)
    if len(parts) != 2 or parts[0] != "ev" or not parts[1].isdigit():
        raise ValueError(
            f"Некорректный ID события {event_id!r}. Ожидается формат ev-01; "
            "сначала вызовите calendar_search_schedule, чтобы получить существующий ID."
        )
    return int(parts[1])


class CalendarService:
    """Calendar use cases backed by a SQLAlchemy session factory."""

    def __init__(self, session_factory: sessionmaker[Session] | str | None = None, user_id: str = "local"):
        self._session_factory = session_factory if callable(session_factory) else get_default_session_factory()
        self._user_id = user_id

    @staticmethod
    def _as_dict(event: CalendarEvent) -> dict:
        return {
            "id": event.public_id,
            "date": event.event_date.isoformat(),
            "start_time": event.start_time.strftime("%H:%M"),
            "end_time": event.end_time.strftime("%H:%M"),
            "title": event.title,
            "description": event.description,
            "tags": event.tags,
        }

    def find_events(self, query: str) -> str:
        q = query.strip()
        with session_scope(self._session_factory) as session:
            repository = CalendarRepository(session, self._user_id)
            events = repository.search(q)
            if not events:
                return f"Событий по запросу {query!r} не найдено. Попробуйте указать дату (например, '2026-10-08') или тему."
            return "Найденные события:\n" + "\n".join(
                f"ID: {event.public_id} | Дата: {event.event_date.isoformat()} | "
                f"Время: {event.start_time:%H:%M}-{event.end_time:%H:%M} | Название: {event.title}"
                for event in events
            )

    def get_event_details(self, event_id: str) -> str:
        with session_scope(self._session_factory) as session:
            event = CalendarRepository(session, self._user_id).get(_numeric_id(event_id))
            if event is None:
                return f"Событие с ID {event_id!r} не найдено. Сначала выполните поиск событий, чтобы получить корректный ID."
            return json.dumps(self._as_dict(event), ensure_ascii=False, indent=2)

    def add_event(self, event_date: str, start_time: str, end_time: str, title: str) -> str:
        day = date.fromisoformat(event_date)
        start, end = time.fromisoformat(start_time), time.fromisoformat(end_time)
        if start >= end:
            return "Ошибка: время начала должно быть раньше времени окончания."
        with session_scope(self._session_factory) as session:
            for event in CalendarRepository(session, self._user_id).on_date(day):
                if start < event.end_time and end > event.start_time:
                    return f"Ошибка: накладка с событием {event.title} ({event.start_time:%H:%M}-{event.end_time:%H:%M})"
            event = CalendarEvent(
                user_id=self._user_id, event_date=day, start_time=start, end_time=end,
                title=title.strip(), description="", tags=[],
            )
            session.add(event)
            session.flush()
            return f"Событие '{event.title}' успешно добавлено (ID: {event.public_id})."

    def delete_event(self, event_id: str) -> str:
        with session_scope(self._session_factory) as session:
            repository = CalendarRepository(session, self._user_id)
            event = repository.get(_numeric_id(event_id))
            if event is None:
                return f"Ошибка: Событие с ID {event_id!r} не найдено для удаления."
            title, public_id = event.title, event.public_id
            session.delete(event)
            return f"Успех: Событие '{title}' (ID: {public_id}) успешно удалено."

    def update_event_details(self, event_id: str, title: str | None = None,
                             description: str | None = None, tags: list[str] | None = None) -> str:
        with session_scope(self._session_factory) as session:
            event = CalendarRepository(session, self._user_id).get(_numeric_id(event_id))
            if event is None:
                return f"Ошибка: Событие с ID {event_id!r} не найдено."
            if title is not None:
                event.title = title.strip()
            if description is not None:
                event.description = description.strip()
            if tags is not None:
                event.tags = [tag.strip() for tag in tags]
            return f"Успех: Метаданные события {event.public_id} успешно обновлены."

    def reschedule_event(self, event_id: str, new_date: str | None = None,
                         new_start_time: str | None = None, new_end_time: str | None = None) -> str:
        with session_scope(self._session_factory) as session:
            repository = CalendarRepository(session, self._user_id)
            event = repository.get(_numeric_id(event_id))
            if event is None:
                return f"Ошибка: Событие с ID {event_id!r} не найдено."
            target_date = date.fromisoformat(new_date) if new_date else event.event_date
            target_start = time.fromisoformat(new_start_time) if new_start_time else event.start_time
            target_end = time.fromisoformat(new_end_time) if new_end_time else event.end_time
            if target_start >= target_end:
                return "Ошибка: время начала должно быть раньше времени окончания."
            for other in repository.on_date(target_date, excluding_id=event.id):
                if target_start < other.end_time and target_end > other.start_time:
                    return f"Ошибка переноса: накладка с существующим событием '{other.title}' ({other.start_time:%H:%M}-{other.end_time:%H:%M})"
            event.event_date, event.start_time, event.end_time = target_date, target_start, target_end
            return f"Успех: Событие {event.public_id} успешно перенесено на {target_date} ({target_start:%H:%M}-{target_end:%H:%M})."

    def get_free_slots(self, event_date: str, working_start: str = "08:00", working_end: str = "19:00") -> str:
        day = date.fromisoformat(event_date)
        start_of_day, end_of_day = time.fromisoformat(working_start), time.fromisoformat(working_end)
        if start_of_day >= end_of_day:
            raise ValueError("working_start must be earlier than working_end")
        with session_scope(self._session_factory) as session:
            events = CalendarRepository(session, self._user_id).on_date(day)
            slots: list[str] = []
            cursor = start_of_day
            for event in events:
                event_start = max(event.start_time, start_of_day)
                event_end = min(event.end_time, end_of_day)
                if event_end <= start_of_day or event_start >= end_of_day:
                    continue
                if cursor < event_start:
                    slots.append(f"{cursor:%H:%M}-{event_start:%H:%M}")
                cursor = max(cursor, event_end)
            if cursor < end_of_day:
                slots.append(f"{cursor:%H:%M}-{end_of_day:%H:%M}")
            if not events:
                return f"На {event_date} весь день свободен с {working_start} до {working_end}."
            if not slots:
                return f"На {event_date} нет свободных окон в рабочее время с {working_start} до {working_end}."
            return f"Свободные окна на {event_date}:\n" + "\n".join(f"- Свободно: {slot}" for slot in slots)
