import os
from langchain_core.tools import tool
from langchain.agents.middleware import wrap_tool_call

from src.schedule.calendar_service import CalendarService
from src.schedule.task_service import TaskService
from langgraph.prebuilt import ToolNode


calendar_json_path = os.path.join(os.path.dirname(__file__), "schedule/schedule.json")
tasks_json_path = os.path.join(os.path.dirname(__file__), "schedule/tasks.json")

cal_service = CalendarService(calendar_json_path)
task_service = TaskService(tasks_json_path)


@tool
def calendar_search_schedule(query: str) -> str:
    """
    Ищет события в расписании по ключевому слову, дате (формат ГГГГ-ММ-ДД)
    или названию (например, '2026-10-08' или 'Unix').
    Возвращает список ID и краткую информацию о событиях.
    """
    return cal_service.find_events(query)

@tool
def calendar_get_event_details(event_id: str) -> str:
    """
    Возвращает детальную информацию о событии (время начала/окончания,
    описание и теги) по строгому ID события, полученному из инструмента search_schedule.
    """
    return cal_service.get_event_details(event_id)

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
    return cal_service.add_event(date, start_time, end_time, title)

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
def task_list() -> str:
    """Возвращает список всех текущих задач."""
    return task_service.get_tasks()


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