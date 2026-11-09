import os
from langchain_core.tools import tool
from langchain.agents.middleware import wrap_tool_call

from src.schedule.calendar_service import CalendarService
from src.schedule.task_service import TaskService
from langgraph.prebuilt import ToolNode

from src.schedule.time_provider import TimeProvider

calendar_json_path = os.path.join(os.path.dirname(__file__), "schedule/schedule.json")
tasks_json_path = os.path.join(os.path.dirname(__file__), "schedule/tasks.json")

calendar_service = CalendarService(calendar_json_path)
task_service = TaskService(tasks_json_path)


@tool
def calendar_search_schedule(query: str) -> str:
    """
    Ищет события в расписании по ключевому слову, дате (формат ГГГГ-ММ-ДД)
    или названию (например, '2026-10-08' или 'Unix').
    Возвращает список ID и краткую информацию о событиях.
    """
    return calendar_service.find_events(query)

@tool
def calendar_get_event_details(event_id: str) -> str:
    """
    Возвращает детальную информацию о событии (время начала/окончания,
    описание и теги) по строгому ID события, полученному из инструмента search_schedule.
    """
    return calendar_service.get_event_details(event_id)

@tool(parse_docstring=True)
def calendar_add_event(date: str, start_time: str, end_time: str, title: str) -> str:
    """
    Создает новую запись в календаре.

    Args:
        date: Дата в формате ГГГГ-ММ-ДД.
        start_time: Время начала ЧЧ:ММ.
        end_time: Время окончания ЧЧ:ММ.
        title: Название события.
    """
    return calendar_service.add_event(date, start_time, end_time, title)

@tool(parse_docstring=True)
def calendar_delete_event(event_id: str) -> str:
    """
    Удаляет или отменяет событие/встречу из календаря по его ID.

    Args:
        event_id: Уникальный идентификатор события, например 'ev-01'.
    """
    return calendar_service.delete_event(event_id)

@tool(parse_docstring=True)
def calendar_update_event_details(event_id: str, title: str = None, description: str = None, tags: list = None) -> str:
    """
    Изменяет текстовые метаданные существующего события (название, описание, теги) по его ID.
    Этот инструмент НЕ меняет дату и время проведения встречи.

    Args:
        event_id: Уникальный идентификатор события (например, 'ev-02').
        title: Новое название события. Передавайте только если нужно изменить.
        description: Новое подробное описание события. Передавайте только если нужно изменить.
        tags: Новый список тегов (ключевых слов) для события. Передавайте только если нужно заменить текущие теги.
    """
    return calendar_service.update_event_details(event_id, title, description, tags)

@tool(parse_docstring=True)
def calendar_reschedule_event(event_id: str, new_date: str = None, new_start_time: str = None, new_end_time: str = None) -> str:
    """
    Переносит событие (встречу) на другую дату или другое время по его ID. 
    Автоматически проверяет, чтобы на целевое время не было накладок с другими событиями.

    Args:
        event_id: Уникальный идентификатор переносимого события (например, 'ev-01').
        new_date: Новая дата в формате ГГГГ-ММ-ДД. Оставьте None, если дата не меняется.
        new_start_time: Новое время начала в формате ЧЧ:ММ. Оставьте None, если не меняется.
        new_end_time: Новое время конца в формате ЧЧ:ММ. Оставьте None, если не меняется.
    """
    return calendar_service.reschedule_event(event_id, new_date, new_start_time, new_end_time)

@tool(parse_docstring=True)
def calendar_get_free_slots(date: str, working_start: str = "08:00", working_end: str = "19:00") -> str:
    """
    Показывает доступные (свободные) временные окна в расписании пользователя на конкретную дату.
    Используйте этот инструмент перед предложением времени встречи, чтобы узнать, когда пользователь свободен.

    Args:
        date: Дата для проверки свободного времени в формате ГГГГ-ММ-ДД.
        working_start: Начало границ рабочего дня в формате ЧЧ:ММ. По умолчанию '08:00'.
        working_end: Конец границ рабочего дня в формате ЧЧ:ММ. По умолчанию '19:00'.
    """
    return calendar_service.get_free_slots(date, working_start, working_end)



@tool(parse_docstring=True)
def task_create(title: str, description: str, deadline: str, parent_id: str = None) -> str:
    """
    Создает задачу в списке дел.

    Args:
        title: Название задачи.
        description: Описание задачи.
        deadline: Дедлайн в формате ГГГГ-ММ-ДД.
        parent_id: ID родительской задачи, если есть.
    """
    return task_service.create_task(title, description, deadline, parent_id)

@tool(parse_docstring=True)
def task_list(status_filter: str = "all") -> str:
    """
    Возвращает список всех задач с их ID, названиями, статусами и дедлайнами.

    Args:
        status_filter: Фильтр по статусу задач. Допустимые значения: 'pending' (только активные), 'completed' (только выполненные), 'all' (все задачи). По умолчанию 'all'.
    """
    return task_service.get_tasks(status_filter)

@tool(parse_docstring=True)
def task_complete(task_id: str) -> str:
    """
    Отмечает задачу как выполненную (завершенную) по её уникальному ID.

    Args:
        task_id: Уникальный идентификатор задачи, например 'task-01' или 'task-05'.
    """
    return task_service.complete_task(task_id)

@tool(parse_docstring=True)
def task_update(task_id: str, title: str = None, description: str = None, deadline: str = None, parent_id: str = None) -> str:
    """
    Изменяет любые существующие параметры задачи по её ID. Передавайте только те аргументы, которые пользователь попросил изменить.

    Args:
        task_id: Уникальный идентификатор изменяемой задачи (например, 'task-02').
        title: Новое название задачи. Оставьте None, если менять не нужно.
        description: Новое описание задачи. Оставьте None, если менять не нужно.
        deadline: Новая дата дедлайна в формате ГГГГ-ММ-ДД. Оставьте None, если менять не нужно.
        parent_id: Новый ID родительской задачи, или пустая строка "", если нужно убрать привязку к родителю. Оставьте None, если менять не нужно.
    """
    return task_service.update_task(task_id, title, description, deadline, parent_id)

@tool(parse_docstring=True)
def task_delete(task_id: str) -> str:
    """
    Удаляет задачу из списка по её ID.

    Args:
        task_id: Уникальный идентификатор задачи для удаления (например, 'task-03').
    """
    return task_service.delete_task(task_id)

@tool(parse_docstring=True)
def task_list_subtasks(parent_id: str) -> str:
    """
    Выводит список всех подзадач, привязанных к конкретной родительской задаче.

    Args:
        parent_id: ID родительской задачи (например, 'task-01'), подзадачи которой нужно найти.
    """
    return task_service.get_subtasks(parent_id)

@tool(parse_docstring=True)
def task_get_details(task_id: str) -> str:
    """
    Возвращает полную информацию по конкретной задаче (включая описание, статус, parent_id) по её ID.

    Args:
        task_id: Уникальный идентификатор задачи, например 'task-01'.
    """
    return task_service.get_task_by_id(task_id)

@tool(parse_docstring=True)
def task_list_by_date_range(start_date: str = None, end_date: str = None) -> str:
    """
    Возвращает список задач, дедлайны которых попадают в указанный диапазон дат.
    Помогает сопоставлять дедлайны задач со встречами в календаре.

    Args:
        start_date: Начальная дата среза в формате ГГГГ-ММ-ДД. Если None — фильтрует без ограничения снизу.
        end_date: Конечная дата среза в формате ГГГГ-ММ-ДД. Если None — фильтрует без ограничения сверху.
    """
    return task_service.get_tasks_in_date_range(start_date, end_date)


@tool(parse_docstring=True)
def time_get_current_time() -> str:
    """
    Возвращает текущую дату, время и день недели в читаемом виде.
    Используйте этот инструмент ВСЕГДА, когда вам нужно узнать, какой сейчас день или который час,
    чтобы сориентироваться в относительных запросах пользователя (например, 'сегодня', 'вчера', 'в эту пятницу').
    """
    return TimeProvider.get_current_time()

@tool(parse_docstring=True)
def time_calculate_days_from_now(days_count: int) -> str:
    """
    Вычисляет дату, которая наступит через указанное количество дней (или была X дней назад, если передать отрицательное число).
    Помогает переводить фразы вроде 'через 3 дня' или '5 дней назад' в точные даты.

    Args:
        days_count: Количество дней для смещения вперед (положительное число) или назад (отрицательное число).
    """
    return TimeProvider.calculate_days_from_now(days_count)

@tool(parse_docstring=True)
def time_get_days_in_month(year_month: str) -> str:
    """
    Возвращает количество дней в конкретном месяце конкретного года.
    Используйте этот инструмент для проверки, существует ли дата (например, есть ли 29 или 30 дней в феврале конкретного года) перед планированием.

    Args:
        year_month: Год и месяц строго в формате 'ГГГГ-ММ' (например, '2026-02').
    """
    return TimeProvider.get_days_in_month(year_month)

@tool(parse_docstring=True)
def time_get_remaining_hours_today() -> str:
    """
    Возвращает количество часов и минут, оставшихся до конца текущего дня (до 23:59:59).
    Помогает оценить, успеет ли пользователь физически выполнить задачу, если дедлайн назначен на сегодня.
    """
    return TimeProvider.get_remaining_hours_today()


class LoggingToolNode(ToolNode):
    def run(self, state, config=None):
        last_message = state['messages'][-1]
        for tool_call in last_message.tool_calls:
            print(f"[Middleware: Tool call] Tool: {tool_call['name']}, Args: {tool_call['args']}")

        return super().run(state, config)

# @wrap_tool_call
# def log_tool_usage(request, handler):
#     print(f"[Middleware: Tool call] Tool: {request.tool_call['name']}, Args: {request.tool_call['args']}")
#     return handler(request)