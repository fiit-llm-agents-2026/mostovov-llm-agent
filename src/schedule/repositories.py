from __future__ import annotations

import logging
from datetime import date, time

from sqlalchemy import String, cast, or_, select
from sqlalchemy.orm import Session

from src.schedule.models import CalendarEvent, Task

logger = logging.getLogger("app.schedule.repository")


class TaskRepository:
    def __init__(self, session: Session, user_id: str):
        self._session = session
        self._user_id = user_id

    def get(self, task_id: int) -> Task | None:
        return self._session.scalar(select(Task).where(Task.id == task_id, Task.user_id == self._user_id))

    def list(self, status: str = "all") -> list[Task]:
        query = select(Task).where(Task.user_id == self._user_id).order_by(Task.deadline, Task.id)
        if status in {"pending", "completed"}:
            query = query.where(Task.status == status)
        return list(self._session.scalars(query))

    def children(self, parent_id: int) -> list[Task]:
        query = select(Task).where(Task.user_id == self._user_id, Task.parent_id == parent_id).order_by(Task.id)
        return list(self._session.scalars(query))


class CalendarRepository:
    def __init__(self, session: Session, user_id: str):
        self._session = session
        self._user_id = user_id

    def get(self, event_id: int) -> CalendarEvent | None:
        return self._session.scalar(select(CalendarEvent).where(
            CalendarEvent.id == event_id, CalendarEvent.user_id == self._user_id
        ))

    def on_date(self, event_date: date, *, excluding_id: int | None = None) -> list[CalendarEvent]:
        query = select(CalendarEvent).where(
            CalendarEvent.user_id == self._user_id,
            CalendarEvent.event_date == event_date,
        ).order_by(CalendarEvent.start_time)
        if excluding_id is not None:
            query = query.where(CalendarEvent.id != excluding_id)
        return list(self._session.scalars(query))

    def search(self, query: str) -> list[CalendarEvent]:
        pattern = f"%{query}%"
        statement = select(CalendarEvent).where(
            CalendarEvent.user_id == self._user_id,
            or_(
                CalendarEvent.title.ilike(pattern),
                CalendarEvent.description.ilike(pattern),
                cast(CalendarEvent.event_date, String).ilike(pattern),
                cast(CalendarEvent.tags, String).ilike(pattern),
            ),
        ).order_by(CalendarEvent.event_date, CalendarEvent.start_time)
        return list(self._session.scalars(statement))
