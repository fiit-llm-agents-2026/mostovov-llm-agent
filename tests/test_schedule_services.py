from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.database.base import Base
from src.schedule.calendar_service import CalendarService
from src.schedule.task_service import TaskService


def make_session_factory():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def test_task_service_persists_task_and_scopes_user():
    session_factory = make_session_factory()
    service = TaskService(session_factory, user_id="user-1")
    other_user_service = TaskService(session_factory, user_id="user-2")

    created = service.create_task("  Подготовить проект  ", "Описание", "2026-11-20")

    assert "task-01" in created
    assert "Подготовить проект" in service.get_tasks("pending")
    assert "Подготовить проект" not in other_user_service.get_tasks()


def test_calendar_service_rejects_overlap_and_returns_free_slots():
    service = CalendarService(make_session_factory(), user_id="user-1")

    created = service.add_event("2026-11-20", "10:00", "11:00", "Пара")
    overlap = service.add_event("2026-11-20", "10:30", "11:30", "Встреча")
    slots = service.get_free_slots("2026-11-20", "09:00", "12:00")

    assert "ev-01" in created
    assert "накладка" in overlap
    assert "09:00-10:00" in slots
    assert "11:00-12:00" in slots
