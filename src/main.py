import os
from dotenv import load_dotenv
import json
import time

from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from schedule.calendar_service import CalendarService
from langchain.agents import create_agent
from langgraph.prebuilt import ToolNode
from langchain.agents.middleware import wrap_tool_call
from langchain_core.utils.function_calling import convert_to_openai_tool
from langfuse import get_client

from src.schedule.task_service import TaskService

PROMPT = "Ты мой личный агент для составления и чтения расписания, составления заметок, назначения задач и встреч."


load_dotenv()

def chat_model(size: str = "cheap", **kwargs):
    """A model object for the configured provider. A dozen lines, copy them once."""
    name = os.environ[f"MODEL_{size.upper()}"]
    secret = os.environ["LLM_API_KEY"]
    if os.getenv("LLM_REASONING_EFFORT"):
        kwargs.setdefault("reasoning_effort", os.environ["LLM_REASONING_EFFORT"])
    kwargs.setdefault("timeout", 120)
    kwargs.setdefault("max_tokens", 8192)
    if os.getenv("LLM_PROVIDER", "openai_compat") == "google_genai":
        return init_chat_model(f"google_genai:{name}", api_key=secret, **kwargs)
    return init_chat_model(
        f"openai:{name}", api_key=secret, base_url=os.environ["LLM_BASE_URL"], **kwargs
    )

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

@wrap_tool_call
def log_tool_usage(request, handler):
    print(f"[Middleware: Tool call] Tool: {request.tool_call['name']}, Args: {request.tool_call['args']}")
    return handler(request)

TOOLS = [calendar_search_schedule, calendar_get_event_details, calendar_add_event, task_create, task_list]

model = chat_model("cheap")
agent = create_agent(model, TOOLS, system_prompt=PROMPT, middleware=[log_tool_usage])

if __name__ == "__main__":
    # for tool in TOOLS:
    #     schema = convert_to_openai_tool(tool)
    #     print(f"\nИнструмент: {tool.name}")
    #     print(json.dumps(schema, indent=2, ensure_ascii=False))
   # QUESTION = "Что у меня запланировано на 2026-10-08? Расскажи подробно про самую первую пару этого дня."
    QUESTION = "Мне поставили пару на 2026-10-07 на 12:50 полтора часа - запиши её в календарь, также на эту пару задали домашнее задание - настроить среду компьютера. Запиши это в мои задачи, дедлайн поставь время начала пары."

    print(f"Вопрос пользователя: {QUESTION}\n")
    config = {"recursion_limit": 8}

    try:
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        config = {"recursion_limit": 8, "callbacks": [handler]}
        print("Langfuse активирован\n")
    except Exception as e:
        config = {"recursion_limit": 8}
        print(f"Не удалось подключить Langfuse: {e}")

    client = get_client()

    result = agent.invoke(
        {"messages": [{"role": "user", "content": QUESTION}]},
        config=config
    )

    for msg in result["messages"]:
        msg.pretty_print()

    if 'handler' in locals():
        client.flush()
        time.sleep(10)

        trace_id = handler.last_trace_id
        trace_data = client.api.trace.get(trace_id).model_dump_json(indent=1)
        print(trace_data)
        with open("runs/session-03-trace.json", "w") as f:
            f.write(trace_data)
#    print(graph.get_graph().draw_mermaid())
