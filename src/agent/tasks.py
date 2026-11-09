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


@tool
def calendar_search_schedule(query: str, *, runtime: ToolRuntime) -> str:
    """Ищет события по ключевому слову, дате, названию, описанию или тегам."""
    return _calendar(runtime).find_events(query)


@tool
def calendar_get_event_details(event_id: str, *, runtime: ToolRuntime) -> str:
    """Возвращает подробности события по ID, полученному из поиска."""
    return _calendar(runtime).get_event_details(event_id)


@tool
def calendar_add_event(date: str, start_time: str, end_time: str, title: str,
                       *, runtime: ToolRuntime) -> str:
    """Создаёт календарное событие после проверки пересечений.

    Args:
        date: Дата в формате ГГГГ-ММ-ДД.
        start_time: Время начала ЧЧ:ММ.
        end_time: Время окончания ЧЧ:ММ.
        title: Название события.
    """
    return _calendar(runtime).add_event(date, start_time, end_time, title)


@tool
def calendar_delete_event(event_id: str, *, runtime: ToolRuntime) -> str:
    """Запрашивает подтверждение и удаляет событие по его ID."""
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


@tool
def calendar_update_event_details(event_id: str, title: str | None = None,
                                  description: str | None = None, tags: list[str] | None = None,
                                  *, runtime: ToolRuntime) -> str:
    """Изменяет название, описание или теги события без изменения времени."""
    return _calendar(runtime).update_event_details(event_id, title, description, tags)


@tool
def calendar_reschedule_event(event_id: str, new_date: str | None = None,
                              new_start_time: str | None = None, new_end_time: str | None = None,
                              *, runtime: ToolRuntime) -> str:
    """Переносит событие по ID с проверкой пересечений."""
    return _calendar(runtime).reschedule_event(event_id, new_date, new_start_time, new_end_time)


@tool
def calendar_get_free_slots(date: str, working_start: str = "08:00", working_end: str = "19:00",
                            *, runtime: ToolRuntime) -> str:
    """Показывает свободные временные окна на выбранную дату.

    Args:
        date: Дата в формате ГГГГ-ММ-ДД.
        working_start: Начало рабочего дня ЧЧ:ММ.
        working_end: Конец рабочего дня ЧЧ:ММ.
    """
    return _calendar(runtime).get_free_slots(date, working_start, working_end)


@tool
def task_create(title: str, description: str, deadline: str, parent_id: str | None = None,
                *, runtime: ToolRuntime) -> str:
    """Создаёт задачу с необязательной родительской задачей.

    Args:
        title: Название задачи.
        description: Описание задачи.
        deadline: Дедлайн ГГГГ-ММ-ДД или пустая строка, если срока нет.
        parent_id: ID родительской задачи, если это подзадача.
    """
    return _tasks(runtime).create_task(title, description, deadline, parent_id)


@tool
def task_list(status_filter: str = "all", *, runtime: ToolRuntime) -> str:
    """Возвращает задачи: pending, completed или all."""
    return _tasks(runtime).get_tasks(status_filter)


@tool
def task_complete(task_id: str, *, runtime: ToolRuntime) -> str:
    """Отмечает задачу и её подзадачи выполненными."""
    return _tasks(runtime).complete_task(task_id)


@tool
def task_update(task_id: str, title: str | None = None, description: str | None = None,
                deadline: str | None = None, parent_id: str | None = None,
                *, runtime: ToolRuntime) -> str:
    """Изменяет поля существующей задачи."""
    return _tasks(runtime).update_task(task_id, title, description, deadline, parent_id)


@tool
def task_delete(task_id: str, *, runtime: ToolRuntime) -> str:
    """Запрашивает подтверждение и удаляет задачу по её ID."""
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


@tool
def task_list_subtasks(parent_id: str, *, runtime: ToolRuntime) -> str:
    """Возвращает подзадачи родительской задачи."""
    return _tasks(runtime).get_subtasks(parent_id)


@tool
def task_get_details(task_id: str, *, runtime: ToolRuntime) -> str:
    """Возвращает полные данные задачи по её ID."""
    return _tasks(runtime).get_task_by_id(task_id)


@tool
def task_list_by_date_range(start_date: str | None = None, end_date: str | None = None,
                            *, runtime: ToolRuntime) -> str:
    """Возвращает задачи с дедлайнами в указанном диапазоне дат."""
    return _tasks(runtime).get_tasks_in_date_range(start_date, end_date)


@tool
def time_get_current_time() -> str:
    """Возвращает текущую дату, время и день недели."""
    return TimeProvider.get_current_time()


@tool
def time_calculate_days_from_now(days_count: int) -> str:
    """Вычисляет дату через указанное число дней или дней назад."""
    return TimeProvider.calculate_days_from_now(days_count)


@tool
def time_get_days_in_month(year_month: str) -> str:
    """Возвращает количество дней в месяце ГГГГ-ММ."""
    return TimeProvider.get_days_in_month(year_month)


@tool
def time_get_remaining_hours_today() -> str:
    """Возвращает время, оставшееся до конца текущего дня."""
    return TimeProvider.get_remaining_hours_today()


class LoggingToolNode(ToolNode):
    """ToolNode variant that records requested tool names and arguments."""

    def run(self, state: Any, config: dict[str, Any] | None = None) -> Any:
        last_message = state["messages"][-1]
        for tool_call in last_message.tool_calls:
            logger.info("Tool call: %s", tool_call["name"])
        return super().run(state, config)
