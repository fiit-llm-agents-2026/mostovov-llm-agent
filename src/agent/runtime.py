import logging
import os
import sqlite3
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import RemoveMessage, SystemMessage
from langchain_openai import OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.sqlite import SqliteStore
from langgraph.checkpoint.sqlite import SqliteSaver
from langmem import create_manage_memory_tool, create_search_memory_tool

from src.agent.AgentState import AgentState
from src.agent.tasks import (
    calendar_add_event,
    calendar_delete_event,
    calendar_get_event_details,
    calendar_get_free_slots,
    calendar_reschedule_event,
    calendar_search_schedule,
    calendar_update_event_details,
    task_complete,
    task_create,
    task_delete,
    task_get_details,
    task_list,
    task_list_by_date_range,
    task_list_subtasks,
    task_update,
    time_calculate_days_from_now,
    time_get_current_time,
    time_get_days_in_month,
    time_get_remaining_hours_today,
)

load_dotenv()
logger = logging.getLogger("app.agent.runtime")

PROMPT = (
    "Ты — продвинутый ИИ-агент, личный ассистент по управлению временем, расписанием и задачами.\n"
    "В твоем распоряжении есть три группы инструментов:\n"
    "1. ВРЕМЯ (time_...): Для относительных дат используй переданный ниже текущий контекст даты и времени. "
    "Сначала вычисли точную дату, прежде чем вызывать календарь или задачи.\n"
    "2. КАЛЕНДАРЬ (calendar_...): Используй для управления сеткой дня, встреч, пар и событий. Перед назначением "
    "встречи обязательно проверяй свободные слоты.\n"
    "3. ЗАДАЧИ (task_...): Используй для To-Do списков, подзадач и дедлайнов.\n\n"
    "ПРАВИЛО РАБОТЫ С ОТНОСИТЕЛЬНЫМ ВРЕМЕНЕМ:\n"
    "Текущие дата, время и часовой пояс обновляются в системном сообщении при каждом вызове модели. "
    "Обычно используй этот свежий контекст для слов 'сегодня', 'завтра' и дней недели. "
    "Если сомневаешься, что контекст актуален, или нужно явно перепроверить время, вызови "
    "`time_get_current_time`. Если арифметика дат нетривиальна, используй "
    "`time_calculate_days_from_now`, затем передавай календарным инструментам конкретную дату.\n\n"
    "ОТВЕТЫ ДОЛЖНЫ БЫТЬ КОМПАКТНЫМИ И ПО СУЩЕСТВУ. Обычно достаточно 1–3 коротких предложений. "
    "Сообщай только результат и необходимые детали: тип записи, дату/время, ID, если он полезен для дальнейших действий. "
    "Не пересказывай запрос, не описывай ход поиска, не повторяй уже известные сведения, не перечисляй похожие записи без просьбы пользователя. "
    "Не добавляй предложения вроде «если понадобится, могу…». Не пиши промежуточные обещания перед вызовом инструментов; ответь после получения результата. "
    "Если действие не выполнено, коротко и прямо укажи причину. Если вызываешь несколько инструментов, делай это последовательно.\n\n"
    "Перед удалением задачи или события инструмент запросит подтверждение пользователя. "
    "Если пользователь отклонит удаление, сообщи об отмене и не вызывай удаление повторно."
)
MEMORY_RULES = """
ПРАВИЛА УПРАВЛЕНИЯ ПАМЯТЬЮ:
1. НИКОГДА не передавай аргумент 'id' при 'action="create"'.
2. При 'action="create"' поле 'content' ДОЛЖНО содержать строку с информацией. Не передавай null.
3. При 'action="update"' или 'action="delete"' используй валидный 'id' из search_memory.
4. Если search_memory ничего не вернул — не обновляй и не удаляй запись.
5. Если инструмент возвращает ошибку, сообщи о ней пользователю и не повторяй вызов с теми же неверными данными.
"""
FULL_PROMPT = PROMPT + "\n\n" + MEMORY_RULES
SUMMARIZE_AFTER = int(os.getenv("SUMMARIZE_AFTER", "4"))


def chat_model(size: str = "cheap", **kwargs: Any):
    """Create a chat model from the environment configuration."""
    name = os.environ[f"MODEL_{size.upper()}"]
    secret = os.environ["LLM_API_KEY"]
    reasoning_effort = os.getenv("LLM_REASONING_EFFORT")
    if reasoning_effort and "@reasoning_effort=" in name:
        logger.warning(
            "Ignoring LLM_REASONING_EFFORT because MODEL_%s already sets it in the model alias",
            size.upper(),
        )
    elif reasoning_effort:
        kwargs.setdefault("reasoning_effort", reasoning_effort)
    kwargs.setdefault("timeout", 120)
    kwargs.setdefault("max_tokens", 8192)
    if os.getenv("LLM_PROVIDER", "openai_compat") == "google_genai":
        return init_chat_model(f"google_genai:{name}", api_key=secret, **kwargs)
    return init_chat_model(
        f"openai:{name}", api_key=secret, base_url=os.environ["LLM_BASE_URL"], **kwargs
    )


MEMORY_DB_PATH = os.getenv("AGENT_MEMORY_DB_PATH", "agent_memory.db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
EMBEDDING_DIMS = int(os.getenv("EMBEDDING_DIMS", "1536"))
embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    check_embedding_ctx_length=False,
    request_timeout=60,
    max_retries=2,
)
memory_conn = sqlite3.connect(MEMORY_DB_PATH, check_same_thread=False, isolation_level=None)
STORE = SqliteStore(
    memory_conn,
    index={"dims": EMBEDDING_DIMS, "embed": embeddings, "fields": ["content"]},
)
STORE.setup()

TOOLS = [
    calendar_search_schedule,
    calendar_get_event_details,
    calendar_add_event,
    calendar_delete_event,
    calendar_update_event_details,
    calendar_reschedule_event,
    calendar_get_free_slots,
    task_create,
    task_list,
    task_complete,
    task_update,
    task_delete,
    task_list_subtasks,
    task_get_details,
    task_list_by_date_range,
    time_get_current_time,
    time_calculate_days_from_now,
    time_get_days_in_month,
    time_get_remaining_hours_today,
]
NAMESPACE = ("agent_memory", "{user_id}")
MEMORY_TOOLS = [
    create_manage_memory_tool(
        namespace=NAMESPACE,
        instructions=(
            "Save only information the user explicitly asks to remember for future conversations. "
            "Search before creating, update existing memories instead of duplicating, and delete "
            "matching memories when asked. Do not save temporary tasks or calendar events."
        ),
    ),
    create_search_memory_tool(namespace=NAMESPACE),
]
LONG_TERM_MEMORY_ENABLED = os.getenv("AGENT_LONG_TERM_MEMORY_ENABLED", "true").lower() not in {
    "0", "false", "no", "off",
}
if LONG_TERM_MEMORY_ENABLED:
    TOOLS.extend(MEMORY_TOOLS)
else:
    logger.info("Long-term agent memory tools are disabled")
TOOL_NODE = ToolNode(TOOLS)
model = chat_model("cheap")
bound_model = model.bind_tools(TOOLS)


def call_model(state: AgentState) -> dict[str, list[Any]]:
    now = datetime.now().astimezone()
    weekdays = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
    time_context = (
        "ТЕКУЩИЕ ДАТА И ВРЕМЯ: "
        f"{weekdays[now.weekday()]}, {now.isoformat(timespec='seconds')} "
        "(локальный часовой пояс процесса)."
    )
    prompt = [SystemMessage(content=f"{FULL_PROMPT}\n\n{time_context}")]
    if state.get("summary"):
        prompt.append(SystemMessage(content=f"Кратко о предыдущем разговоре: {state['summary']}"))
    prompt.extend(state["messages"])
    return {"messages": [bound_model.invoke(prompt)]}


def summarize_conversation(state: AgentState) -> dict[str, Any]:
    summary_response = model.invoke(
        state["messages"] + [SystemMessage(content=(
            "Сохрани только краткий рабочий контекст для следующих ходов: намерение пользователя, " 
            "выполненные действия, подтвержденные результаты, важные ID и ожидающие подтверждения. " 
            "Не пересказывай реплики и не добавляй выводов. Используй короткие пункты."
        ))]
    )
    removals = [RemoveMessage(id=message.id) for message in state["messages"][:-2]]
    return {"summary": summary_response.content, "messages": removals}


def should_continue(state: AgentState, use_summary: bool = False) -> str:
    if state["messages"][-1].tool_calls:
        return "tools"
    if use_summary and len(state["messages"]) > SUMMARIZE_AFTER:
        return "summarize"
    return END


_sqlite_connections: list[sqlite3.Connection] = []


def create_graph(use_summary: bool = False, checkpointer: Any | None = None):
    """Compile the shared agent graph with an injected checkpoint backend."""
    if checkpointer is None:
        connection = sqlite3.connect("tickets.db", check_same_thread=False)
        _sqlite_connections.append(connection)
        checkpointer = SqliteSaver(connection)

    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_node("tools", TOOL_NODE)
    if use_summary:
        builder.add_node("summarize", summarize_conversation)
        builder.add_edge("summarize", END)
    builder.add_edge(START, "model")
    builder.add_edge("tools", "model")
    builder.add_conditional_edges("model", lambda state: should_continue(state, use_summary))
    return builder.compile(checkpointer=checkpointer, store=STORE)


def close_runtime() -> None:
    """Close local SQLite resources when an entry point shuts down."""
    for connection in _sqlite_connections:
        try:
            connection.close()
        except Exception:
            logger.exception("Failed to close graph checkpoint connection")
    _sqlite_connections.clear()
    memory_conn.close()
