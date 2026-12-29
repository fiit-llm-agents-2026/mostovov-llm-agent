import json
import logging
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.database.session import get_default_session_factory, session_scope
from src.schedule.models import Task
from src.schedule.repositories import TaskRepository

logger = logging.getLogger("app.schedule.tasks")


def _numeric_id(task_id: str) -> int:
    parts = task_id.strip().split("-", maxsplit=1)
    if len(parts) != 2 or parts[0] != "task" or not parts[1].isdigit():
        raise ValueError(
            f"Некорректный ID задачи {task_id!r}. Ожидается формат task-01; "
            "сначала вызовите task_list, чтобы получить существующий ID."
        )
    return int(parts[1])


class TaskService:
    """Task use cases backed by a SQLAlchemy session factory."""

    def __init__(self, session_factory: sessionmaker[Session] | str | None = None, user_id: str = "local"):
        # The path argument keeps the pre-refactor agent wiring import-compatible.
        self._session_factory = session_factory if callable(session_factory) else get_default_session_factory()
        self._user_id = user_id

    def create_task(self, title: str, description: str = "", deadline: str = "", parent_id: str | None = None) -> str:
        try:
            with session_scope(self._session_factory) as session:
                parent_numeric_id = _numeric_id(parent_id) if parent_id else None
                if parent_numeric_id is not None and TaskRepository(session, self._user_id).get(parent_numeric_id) is None:
                    return f"Ошибка: родительская задача {parent_id!r} не найдена среди ваших задач. Вызовите task_list и передайте ID из результата."
                task = Task(
                    user_id=self._user_id,
                    title=title.strip(),
                    description=description.strip(),
                    deadline=date.fromisoformat(deadline.strip()) if deadline.strip() else None,
                    parent_id=parent_numeric_id,
                )
                session.add(task)
                session.flush()
                result = f"Задача '{task.title}' создана (ID: {task.public_id})."
            return result
        except Exception:
            logger.exception("Failed to create task for user %s", self._user_id)
            raise

    def get_tasks(self, status_filter: str = "all") -> str:
        with session_scope(self._session_factory) as session:
            tasks = TaskRepository(session, self._user_id).list(status_filter)
            if not tasks:
                return f"Задач со статусом '{status_filter}' не найдено."
            return "\n".join(
                f"{'[X]' if task.status == 'completed' else '[ ]'} ID: {task.public_id} | "
                f"{task.title} (Дедлайн: {task.deadline.isoformat() if task.deadline else 'не задан'})"
                f"{f' | Подзадача для task-{task.parent_id:02d}' if task.parent_id else ''}"
                for task in tasks
            )

    def complete_task(self, task_id: str) -> str:
        numeric_id = _numeric_id(task_id)
        with session_scope(self._session_factory) as session:
            repository = TaskRepository(session, self._user_id)
            task = repository.get(numeric_id)
            if task is None:
                return f"Ошибка: задача {task_id!r} не найдена среди ваших задач. Вызовите task_list и передайте ID из результата."
            task.status = "completed"
            subtasks = repository.children(numeric_id)
            completed_count = 0
            for subtask in subtasks:
                if subtask.status != "completed":
                    subtask.status = "completed"
                    completed_count += 1
            suffix = f" и её подзадач ({completed_count} шт.)" if completed_count else ""
            return f"Успех: Статус задачи '{task.title}' (ID: {task.public_id}){suffix} изменен на 'Выполнено'."

    def update_task(self, task_id: str, title: str | None = None, description: str | None = None,
                    deadline: str | None = None, parent_id: str | None = None) -> str:
        numeric_id = _numeric_id(task_id)
        with session_scope(self._session_factory) as session:
            repository = TaskRepository(session, self._user_id)
            task = repository.get(numeric_id)
            if task is None:
                return f"Ошибка: задача {task_id!r} не найдена среди ваших задач. Вызовите task_list и передайте ID из результата."
            if title is not None:
                task.title = title.strip()
            if description is not None:
                task.description = description.strip()
            if deadline is not None:
                task.deadline = date.fromisoformat(deadline.strip()) if deadline.strip() else None
            if parent_id is not None:
                new_parent_id = _numeric_id(parent_id) if parent_id.strip() else None
                if new_parent_id == numeric_id:
                    return "Ошибка: задача не может быть родителем самой себе."
                if new_parent_id is not None and repository.get(new_parent_id) is None:
                    return f"Ошибка: родительская задача {parent_id!r} не найдена среди ваших задач. Вызовите task_list и передайте ID из результата."
                task.parent_id = new_parent_id
            return f"Успех: Задача {task.public_id} успешно обновлена."

    def delete_task(self, task_id: str) -> str:
        numeric_id = _numeric_id(task_id)
        with session_scope(self._session_factory) as session:
            repository = TaskRepository(session, self._user_id)
            task = repository.get(numeric_id)
            if task is None:
                return f"Ошибка: задача {task_id!r} не найдена среди ваших задач. Вызовите task_list и передайте ID из результата."
            title, public_id = task.title, task.public_id
            for subtask in repository.children(numeric_id):
                subtask.parent_id = None
            session.delete(task)
            return f"Успех: Задача '{title}' (ID: {public_id}) удалена."

    def get_subtasks(self, parent_id: str) -> str:
        numeric_id = _numeric_id(parent_id)
        with session_scope(self._session_factory) as session:
            subtasks = TaskRepository(session, self._user_id).children(numeric_id)
            if not subtasks:
                return f"У задачи {parent_id} нет подзадач."
            lines = [f"Подзадачи для {parent_id}:"]
            lines.extend(
                f"  {'[X]' if task.status == 'completed' else '[ ]'} ID: {task.public_id} | "
                f"{task.title} (Дедлайн: {task.deadline.isoformat() if task.deadline else 'не задан'})"
                for task in subtasks
            )
            return "\n".join(lines)

    def get_task_by_id(self, task_id: str) -> str:
        with session_scope(self._session_factory) as session:
            task = TaskRepository(session, self._user_id).get(_numeric_id(task_id))
            if task is None:
                return f"Ошибка: задача {task_id!r} не найдена среди ваших задач. Вызовите task_list и передайте ID из результата."
            return json.dumps({
                "id": task.public_id, "title": task.title, "description": task.description,
                "deadline": task.deadline.isoformat() if task.deadline else None,
                "parent_id": f"task-{task.parent_id:02d}" if task.parent_id else None,
                "status": task.status,
            }, ensure_ascii=False, indent=2)

    def get_tasks_in_date_range(self, start_date: str | None = None, end_date: str | None = None) -> str:
        start = date.fromisoformat(start_date.strip()) if start_date else None
        end = date.fromisoformat(end_date.strip()) if end_date else None
        with session_scope(self._session_factory) as session:
            query = select(Task).where(Task.user_id == self._user_id, Task.deadline.is_not(None))
            if start is not None:
                query = query.where(Task.deadline >= start)
            if end is not None:
                query = query.where(Task.deadline <= end)
            tasks = list(session.scalars(query.order_by(Task.deadline, Task.id)))
            if not tasks:
                return f"Задач в диапазоне дат с {start_date} по {end_date} не найдено."
            lines = [f"Задачи в диапазоне {start_date or '...'} — {end_date or '...'}:"]
            lines.extend(
                f"  {'[X]' if task.status == 'completed' else ''} ID: {task.public_id} | "
                f"{task.title} (Дедлайн: {task.deadline.isoformat()})" for task in tasks
            )
            return "\n".join(lines)
