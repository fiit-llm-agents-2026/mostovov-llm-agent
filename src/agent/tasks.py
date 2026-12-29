import logging
from typing import Any

from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.types import interrupt

from src.database.session import get_default_session_factory
from src.schedule.calendar_service import CalendarService
from src.schedule.task_service import TaskService
from src.schedule.time_provider import TimeProvider

logger = logging.getLogger("app.agent.tools")


def _user_id(runtime: ToolRuntime) -> str:
    configurable = runtime.config.get("configurable", {})
    return str(configurable.get("user_id", "local"))


def _calendar(runtime: ToolRuntime) -> CalendarService:
    return CalendarService(get_default_session_factory(), user_id=_user_id(runtime))


def _tasks(runtime: ToolRuntime) -> TaskService:
    return TaskService(get_default_session_factory(), user_id=_user_id(runtime))


@tool(parse_docstring=True)
def calendar_search_schedule(query: str, *, runtime: ToolRuntime) -> str:
    """Ищет события по ключевому слову, дате, названию, описанию или тегам.

    Args:
        query: Текст для поиска; например, 'математика' или '2027-03-17'.
    """
    return _calendar(runtime).find_events(query)


@tool(parse_docstring=True)
def calendar_get_event_details(event_id: str, *, runtime: ToolRuntime) -> str:
    """Возвращает подробности события по ID, полученному из поиска.

    Args:
        event_id: Читаемый ID события вида ev-01 из calendar_search_schedule.
    """
    return _calendar(runtime).get_event_details(event_id)


@tool(parse_docstring=True)
def calendar_add_event(date: str, start_time: str, end_time: str, title: str,
                       *, runtime: ToolRuntime) -> str:
    """Создаёт календарное событие после проверки пересечений.

    Args:
        date: Дата события ГГГГ-ММ-ДД; например, 2027-03-17.
        start_time: Время начала ЧЧ:ММ; например, 10:00.
        end_time: Время окончания ЧЧ:ММ; например, 11:00.
        title: Короткое название события; например, 'Встреча по проекту'.
    """
    return _calendar(runtime).add_event(date, start_time, end_time, title)


@tool(parse_docstring=True)
def calendar_delete_event(event_id: str, *, runtime: ToolRuntime) -> str:
    """Запрашивает подтверждение пользователя и удаляет выбранное событие.

    Args:
        event_id: Читаемый ID события вида ev-01, полученный через поиск.
    """
    details = _calendar(runtime).get_event_details(event_id)
    if details.startswith("Ошибка:"):
        return details
    decision = interrupt({
        "action": "delete_calendar_event",
        "event_id": event_id,
        "details": details,
        "allowed_decisions": ["approve", "reject", "edit"],
    })

    if isinstance(decision, dict) and decision.get("type") == "edit":
        comment = decision.get("comment", "")
        return f"Пользователь запросил изменение/отменил удаление события {event_id} с комментарием: '{comment}'. Учти этот комментарий и предложи альтернативное действие."
    if not isinstance(decision, dict) or decision.get("type") != "approve":
        return f"Удаление события {event_id} отменено пользователем. Событие не удалено."
    return _calendar(runtime).delete_event(event_id)


@tool(parse_docstring=True)
def calendar_update_event_details(event_id: str, title: str | None = None,
                                  description: str | None = None, tags: list[str] | None = None,
                                  *, runtime: ToolRuntime) -> str:
    """Изменяет название, описание или теги события без изменения времени.

    Args:
        event_id: Читаемый ID события вида ev-01, полученный через поиск.
        title: Новое название; например, 'Встреча с куратором', или null без изменений.
        description: Новое описание, например 'Обсудить план'; null оставляет прежнее.
        tags: Новый список тегов, например ['учёба']; null оставляет прежние теги.
    """
    return _calendar(runtime).update_event_details(event_id, title, description, tags)


@tool(parse_docstring=True)
def calendar_reschedule_event(event_id: str, new_date: str | None = None,
                              new_start_time: str | None = None, new_end_time: str | None = None,
                              *, runtime: ToolRuntime) -> str:
    """Переносит событие по ID и проверяет пересечения.

    Args:
        event_id: Читаемый ID события вида ev-01, полученный через поиск.
        new_date: Новая дата ГГГГ-ММ-ДД, например 2027-03-18; null сохраняет дату.
        new_start_time: Новое начало ЧЧ:ММ, например 14:00; null сохраняет время.
        new_end_time: Новый конец ЧЧ:ММ, например 15:00; null сохраняет время.
    """
    return _calendar(runtime).reschedule_event(event_id, new_date, new_start_time, new_end_time)


@tool(parse_docstring=True)
def calendar_get_free_slots(date: str, working_start: str = "08:00", working_end: str = "19:00",
                            *, runtime: ToolRuntime) -> str:
    """Показывает свободные временные окна на выбранную дату.

    Args:
        date: Дата поиска ГГГГ-ММ-ДД; например, 2027-03-17.
        working_start: Начало интервала ЧЧ:ММ; например, 08:00.
        working_end: Конец интервала ЧЧ:ММ; например, 19:00.
    """
    return _calendar(runtime).get_free_slots(date, working_start, working_end)


@tool(parse_docstring=True)
def task_create(title: str, description: str, deadline: str, parent_id: str | None = None,
                *, runtime: ToolRuntime) -> str:
    """Создаёт задачу с необязательной родительской задачей.

    Args:
        title: Короткое название; например, 'Подготовить демо'.
        description: Что нужно сделать; например, 'Проверить живой запуск'.
        deadline: Дедлайн ГГГГ-ММ-ДД, например 2027-03-17, или пустая строка без срока.
        parent_id: Читаемый ID родительской задачи вида task-01 или null для обычной задачи.
    """
    return _tasks(runtime).create_task(title, description, deadline, parent_id)


@tool(parse_docstring=True)
def task_list(status_filter: str = "all", *, runtime: ToolRuntime) -> str:
    """Возвращает задачи указанного статуса.

    Args:
        status_filter: Статус pending, completed или all; например, 'pending'.
    """
    return _tasks(runtime).get_tasks(status_filter)


@tool(parse_docstring=True)
def task_complete(task_id: str, *, runtime: ToolRuntime) -> str:
    """Отмечает задачу и её подзадачи выполненными.

    Args:
        task_id: Читаемый ID задачи вида task-01, полученный из списка задач.
    """
    return _tasks(runtime).complete_task(task_id)


@tool(parse_docstring=True)
def task_update(task_id: str, title: str | None = None, description: str | None = None,
                deadline: str | None = None, parent_id: str | None = None,
                *, runtime: ToolRuntime) -> str:
    """Изменяет поля существующей задачи.

    Args:
        task_id: Читаемый ID задачи вида task-01, полученный из списка задач.
        title: Новое название, например 'Подготовить отчёт', или null без изменений.
        description: Новое описание, например 'Сверить таблицы', или null без изменений.
        deadline: Новый дедлайн ГГГГ-ММ-ДД, например 2027-03-17; пустая строка убирает срок.
        parent_id: ID родительской задачи вида task-01, пустая строка убирает родителя.
    """
    return _tasks(runtime).update_task(task_id, title, description, deadline, parent_id)


@tool(parse_docstring=True)
def task_delete(task_id: str, *, runtime: ToolRuntime) -> str:
    """Запрашивает подтверждение пользователя и удаляет выбранную задачу.

    Args:
        task_id: Читаемый ID задачи вида task-01, полученный из списка задач.
    """
    details = _tasks(runtime).get_task_by_id(task_id)
    if details.startswith("Ошибка:"):
        return details
    decision = interrupt({
        "action": "delete_task",
        "task_id": task_id,
        "details": details,
        "allowed_decisions": ["approve", "reject", "edit"],
    })

    if isinstance(decision, dict) and decision.get("type") == "edit":
        comment = decision.get("comment", "")
        return f"Пользователь запросил изменение/отменил удаление задачи {task_id} с комментарием: '{comment}'. Учти этот комментарий и предложи альтернативное действие."
    if not isinstance(decision, dict) or decision.get("type") != "approve":
        return f"Удаление задачи {task_id} отменено пользователем. Задача не удалена."
    return _tasks(runtime).delete_task(task_id)


@tool(parse_docstring=True)
def task_list_subtasks(parent_id: str, *, runtime: ToolRuntime) -> str:
    """Возвращает подзадачи выбранной родительской задачи.

    Args:
        parent_id: Читаемый ID родительской задачи вида task-01 из списка задач.
    """
    return _tasks(runtime).get_subtasks(parent_id)


@tool(parse_docstring=True)
def task_get_details(task_id: str, *, runtime: ToolRuntime) -> str:
    """Возвращает подробности задачи по её ID.

    Args:
        task_id: Читаемый ID задачи вида task-01, полученный из списка задач.
    """
    return _tasks(runtime).get_task_by_id(task_id)


@tool(parse_docstring=True)
def task_list_by_date_range(start_date: str | None = None, end_date: str | None = None,
                            *, runtime: ToolRuntime) -> str:
    """Возвращает задачи с дедлайнами в указанном диапазоне дат.

    Args:
        start_date: Начало диапазона ГГГГ-ММ-ДД, например 2027-03-01, или null без границы.
        end_date: Конец диапазона ГГГГ-ММ-ДД, например 2027-03-31, или null без границы.
    """
    return _tasks(runtime).get_tasks_in_date_range(start_date, end_date)


@tool(parse_docstring=True)
def time_get_current_time() -> str:
    """Возвращает текущие дату, время и день недели. Аргументы не нужны."""
    return TimeProvider.get_current_time()


@tool(parse_docstring=True)
def time_calculate_days_from_now(days_count: int) -> str:
    """Вычисляет дату через указанное число дней или дней назад.

    Args:
        days_count: Число дней; например, 5 для даты через пять дней или -2 для двух дней назад.
    """
    return TimeProvider.calculate_days_from_now(days_count)


@tool(parse_docstring=True)
def time_get_days_in_month(year_month: str) -> str:
    """Возвращает количество дней в выбранном месяце.

    Args:
        year_month: Год и месяц в формате ГГГГ-ММ; например, 2027-03.
    """
    return TimeProvider.get_days_in_month(year_month)


@tool(parse_docstring=True)
def time_get_remaining_hours_today() -> str:
    """Возвращает количество времени до конца текущего дня. Аргументы не нужны."""
    return TimeProvider.get_remaining_hours_today()


class LoggingToolNode(ToolNode):
    """ToolNode variant that records requested tool names and arguments."""

    def run(self, state: Any, config: dict[str, Any] | None = None) -> Any:
        last_message = state["messages"][-1]
        for tool_call in last_message.tool_calls:
            logger.info("Tool call: %s", tool_call["name"])
        return super().run(state, config)
