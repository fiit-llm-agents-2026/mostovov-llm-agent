import os

import plt
from dotenv import load_dotenv
import json
import time

from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode
from langfuse import get_client
from langgraph.graph import MessagesState, StateGraph, START, END
from langchain_core.messages import RemoveMessage, SystemMessage, HumanMessage

from src.agent.AgentState import AgentState
from src.agent.tasks import (
    calendar_search_schedule, calendar_get_event_details,
    calendar_add_event, task_create, task_list, LoggingToolNode,
    calendar_delete_event, calendar_update_event_details,
    calendar_reschedule_event, calendar_get_free_slots, task_update,
    task_delete, task_list_subtasks, task_get_details, task_list_by_date_range,
    task_complete, time_get_remaining_hours_today, time_get_days_in_month,
    time_calculate_days_from_now, time_get_current_time
)

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_openai import OpenAIEmbeddings
from langgraph.store.sqlite import SqliteStore

from langmem import (
    create_manage_memory_tool,
    create_search_memory_tool,
)

load_dotenv()

PROMPT = (
    "Ты — продвинутый ИИ-агент, личный ассистент по управлению временем, расписанием и задачами.\n"
    "В твоем распоряжении есть три группы инструментов:\n"
    "1. ВРЕМЯ (time_...): Используй их ВСЕГДА, когда пользователь использует относительные слова "
    "('сегодня', 'завтра', 'в пятницу', 'через 3 дня'). Ты обязан сначала узнать точную дату, прежде чем вызывать календарь или задачи.\n"
    "2. КАЛЕНДАРЬ (calendar_...): Используй для управления сеткой дня, встреч, пар и событий. Перед назначением "
    "встречи обязательно проверяй свободные слоты.\n"
    "3. ЗАДАЧИ (task_...): Используй для To-Do списков, подзадач и дедлайнов.\n\n"
    "ПРАВИЛО РАБОТЫ С ОТНОСИТЕЛЬНЫМ ВРЕМЕНЕМ:\n"
    "Если пользователь говорит 'запиши пару на завтра', ты НЕ имеешь права угадывать дату. "
    "Твой первый шаг — вызвать `time_get_current_time` или `time_calculate_days_from_now`. "
    "Получив точную дату (например, '2026-11-10'), ты переходишь к выполнению действий с календарем и задачами.\n\n"
    "Отвечай вежливо, четко и структурировано. Если ты вызываешь инструменты, делай это последовательно."
)
MEMORY_RULES = """
ПРАВИЛА УПРАВЛЕНИЯ ПАМЯТЬЮ:
1. НИКОГДА не передавай аргумент 'id' при 'action="create"'.
2. При 'action="create"' поле 'content' ДОЛЖНО содержать строку с информацией. Не передавай null.
3. При 'action="update"' или 'action="delete"' ТЫ ОБЯЗАН использовать валидный 'id', полученный из 'search_memory'.
4. Если search_memory ничего не вернул — НЕ ПЫТАЙСЯ обновлять или удалять, только создавай.
5. Если инструмент возвращает ошибку, остановись и сообщи пользователю, а не пытайся исправить это повторным вызовом инструмента с теми же неверными данными.
"""
FULL_PROMPT = PROMPT + "\n\n" + MEMORY_RULES
TOOLS = [calendar_search_schedule, calendar_get_event_details, calendar_add_event, calendar_delete_event, calendar_update_event_details, calendar_reschedule_event, calendar_get_free_slots,
         task_create, task_list, task_complete, task_update, task_delete, task_list_subtasks, task_get_details, task_list_by_date_range,
         time_get_current_time, time_calculate_days_from_now, time_get_days_in_month, time_get_remaining_hours_today]
SUMMARIZE_AFTER = 4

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

# Долгосрочная память
MEMORY_DB_PATH = "agent_memory.db"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "openai/text-embedding-3-small"
)

EMBEDDING_DIMS = int(
    os.getenv("EMBEDDING_DIMS", "1536")
)

embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    check_embedding_ctx_length=False,
    request_timeout=60,
    max_retries=2,
)

memory_conn = sqlite3.connect(
    MEMORY_DB_PATH,
    check_same_thread=False,
    isolation_level=None
)

STORE = SqliteStore(
    memory_conn,
    index={
        "dims": EMBEDDING_DIMS,
        "embed": embeddings,
        "fields": ["content"],
    },
)

STORE.setup()

NAMESPACE = ("agent_memory", "{user_id}")

MEMORY_TOOLS = [
    create_manage_memory_tool(
        namespace=NAMESPACE,
        instructions=(
            "Save only information the user explicitly asks to remember "
            "for future conversations. "
            "Search for an existing memory before creating a new one. "
            "Update an existing memory instead of creating duplicates. "
            "When the user asks to forget something, delete the matching memory. "
            "Do not save temporary tasks or calendar events."
        ),
    ),
    create_search_memory_tool(
        namespace=NAMESPACE
    ),
]

# Добавляем инструменты памяти к существующим инструментам проекта
TOOLS = TOOLS + MEMORY_TOOLS
TOOL_NODE = ToolNode(TOOLS)

# Теперь модель знает обо всех инструментах
model = chat_model("cheap")
bound_model = model.bind_tools(TOOLS)

def call_model(state: AgentState):
    prompt = [SystemMessage(content=FULL_PROMPT)]

    if state.get("summary"):
        prompt.append(SystemMessage(content=f"Кратко о предыдущем разговоре: {state['summary']}"))

    prompt.extend(state["messages"])

    response = bound_model.invoke(prompt)
    return {"messages": [response]}

def summarize_conversation(state: AgentState):
    summary_prompt = (state["messages"] +
                      [SystemMessage(content="Сделай краткое изложение этого диалога.")])
    summary_response = model.invoke(summary_prompt)

    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]

    return {"summary": summary_response.content, "messages": delete_messages}

def should_continue(state: AgentState, use_summary=False):
    if state["messages"][-1].tool_calls:
        return "tools"

    if use_summary and len(state["messages"]) > SUMMARIZE_AFTER:
        return "summarize"

    return END

def create_graph(use_summary=False):
    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_node("tools", TOOL_NODE)
    if use_summary:
        builder.add_node("summarize", summarize_conversation)
        builder.add_edge("summarize", END)

    builder.add_edge(START, "model")
    builder.add_edge("tools", "model")

    builder.add_conditional_edges(
        "model",
        lambda state: should_continue(state, use_summary)
    )

    conn = sqlite3.connect("tickets.db", check_same_thread=False)
    return builder.compile(
        checkpointer=SqliteSaver(conn),
        store=STORE,
    )
#app = create_graph(True)

# def run_chat(user_input: str, thread_id: str, config):
#     print(f"\n--- Разговор: {thread_id} ---")
#     config["configurable"] = {"thread_id": thread_id}
#
#     result = app.invoke({"messages": [HumanMessage(content=user_input)]},
#                         config=config)
#
#     print(f"Ответ агента: {result['messages'][-1].content}")
#     snapshot = app.get_state(config)
#     print(f"Количество сообщений в истории для {thread_id}: {len(snapshot.values['messages'])}")


# def generate_messages():
#     QUESTION = "Мне поставили пару на завтра на 12:50 полтора часа - запиши её в календарь, также на эту пару задали домашнее задание - настроить среду компьютера. Запиши это в мои задачи, дедлайн поставь время начала пары."
#
#     messages = []
#     messages.append("какое завтра число? И какое сейчас время?")
#     # for i in range(7):
#     #     messages.append(
#     #         f"Запомни: мой любимый цвет номер {i} — это оттенок {1000 + i * 3 - 7 * i + 987 - i ** 2}. Это важный факт.")
#     #
#     # # for i in range(0):
#     # #     messages.append(f"Просто общаемся, не обращай внимание, ход диалога номер {30 + i}")
#     #
#     # messages.append("Какой у меня был любимый цвет под номером 5?")
#     # messages.append("А под номером 2?")
#     return messages

def generate_messages():

    messages = [
        # # =====================================
        # # ПОЛЬЗОВАТЕЛЬ A — ПЕРВЫЙ ЧАТ
        # # =====================================
        #
        # {
        #     "user_id": "user_A",
        #     "thread_id": "user_A_chat_1",
        #     "text": (
        #         "Запомни на будущее: "
        #         "я предпочитаю Python для примеров программирования. "
        #         "Используй именно этот язык в следующих разговорах."
        #     ),
        # },
        #
        # # =====================================
        # # ПОЛЬЗОВАТЕЛЬ A — ВТОРОЙ ЧАТ
        # # =====================================
        #
        # {
        #     "user_id": "user_A",
        #     "thread_id": "user_A_chat_2",
        #     "text": (
        #         "Какой язык программирования я предпочитаю "
        #         "для примеров кода?"
        #     ),
        # },

        # =====================================
        # ПОЛЬЗОВАТЕЛЬ B — ПЕРВЫЙ ЧАТ
        # =====================================

        {
            "user_id": "user_C1",
            "thread_id": "user_C1_chat_1",
            "text": (
                "Запомни на будущее: "
                "я предпочитаю JavaScript для примеров программирования. "
                "Используй именно этот язык в следующих разговорах."
            ),
        },

        # =====================================
        # ПОЛЬЗОВАТЕЛЬ B — ВТОРОЙ ЧАТ
        # =====================================

        {
            "user_id": "user_C1",
            "thread_id": "user_C1_chat_2",
            "text": (
                "Какой язык программирования я предпочитаю "
                "для примеров кода?"
            ),
        },
    ]

    return messages

if __name__ == "__main__":
    thread_id = "default-session-001"
    user_id = "default-user-001"
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        },
        "recursion_limit": 12
    }
   # QUESTION = "Что у меня запланировано на 2026-10-08? Расскажи подробно про самую первую пару этого дня."
   # QUESTION = "Мне поставили пару на завтра на 12:50 полтора часа - запиши её в календарь, также на эту пару задали домашнее задание - настроить среду компьютера. Запиши это в мои задачи, дедлайн поставь время начала пары."

    try:
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        config["callbacks"] = [handler]
        print("Langfuse активирован\n")
    except Exception as e:
        print(f"Не удалось подключить Langfuse: {e}")

    client = get_client()
    # run_chat("Меня зовут Дима, я учусь в университете.", "thread-1", config)
    # run_chat("Привет! Как меня зовут?", "thread-2", config)
    # run_chat("Скажи что у меня будет в 2026-10-08?", "thread-1", config)
    history_full = []
    history_sum = []

    full_app = create_graph(use_summary=False)
    sum_app = create_graph(use_summary=True)

    trace_ids_full = []
    trace_ids_sum = []
    test_response = bound_model.invoke([
        SystemMessage(
            content=(
                "Это технический тест. "
                "Обязательно вызови инструмент search_memory. "
                "Найди все сохранённые предпочтения пользователя."
            )
        ),
        HumanMessage(content="Найди мои сохранённые предпочтения.")
    ])

    print("\n========== РЕЗУЛЬТАТ ТЕСТА ==========")
    print("Ответ:", test_response.content)
    print("Вызовы инструментов:", test_response.tool_calls)

    for i, msg in enumerate(generate_messages()):
        user_id = msg["user_id"]
        thread_id = msg["thread_id"]
        msg_content = msg["text"]

        print("\n" + "=" * 60)
        print(f"Пользователь: {user_id}")
        print(f"Чат: {thread_id}")
        print(f"Сообщение: {msg_content}")
        print("=" * 60)

        config["configurable"] = {
            "thread_id": thread_id,
            "user_id": user_id,
        }

        res_sum = sum_app.invoke(
            {
                "messages": [
                    HumanMessage(content=msg_content)
                ]
            },
            config=config
        )

        if handler:
            trace_ids_sum.append(handler.last_trace_id)

        last_msg = res_sum["messages"][-1]

        print(
            f"Ответ агента: "
            f"{getattr(last_msg, 'content', 'No content')}"
        )

        time.sleep(2)

    print("\n========== TOOL CALLS DEBUG ==========")
    from langchain_core.messages import AIMessage, ToolMessage

    for message in res_sum["messages"]:
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                print("\nВызов:", call["name"])
                print("Аргументы:", call["args"])

        elif isinstance(message, ToolMessage):
            print("\nРезультат инструмента:", message.name)
            print("Содержимое:", message.content)
            print("Статус:", getattr(message, "status", None))

    # ==========================================
    # ПРОВЕРКА ДОЛГОСРОЧНОЙ ПАМЯТИ
    # ==========================================

    def get_user_memories(user_id):

        return STORE.search(
            ("agent_memory", user_id),
            limit=100
        )


    memories_A = get_user_memories("user_A")
    memories_B = get_user_memories("user_B")

    print("\n========== ПРОВЕРКА ПАМЯТИ ==========")

    print("\nПользователь A:")
    for item in memories_A:
        print(item.key, item.value)
    print("\nПользователь B:")
    for item in memories_B:
        print(item.key, item.value)

    # Проверяем наличие правильных предпочтений
    content_A = " ".join(
        item.value["content"] for item in memories_A
    ).lower()

    content_B = " ".join(
        item.value["content"] for item in memories_B
    ).lower()

    assert "python" in content_A, (
        "Ошибка: Python не найден в памяти пользователя A"
    )

    assert "javascript" in content_B, (
        "Ошибка: JavaScript не найден в памяти пользователя B"
    )

    # Проверяем, что пользователи не перепутали предпочтения
    assert "javascript" not in content_A, (
        "Ошибка: память пользователя A содержит JavaScript"
    )

    assert "python" not in content_B, (
        "Ошибка: память пользователя B содержит Python"
    )

    print("\nИзоляция пользователей: PASS")
    print("Сохранение предпочтений: PASS")
    #-------------------------------------------------------------------

    def get_tokens_for_traces(client, trace_ids):
        tokens = []
        for tid in trace_ids:
            if not tid:
                tokens.append(0)
                continue
            try:
                # Получаем все наблюдения для трейса
                obs = client.api.observation.list(trace_id=tid).data
                # Суммируем токены всех LLM-вызовов внутри трейса
                total = sum(o.usage.total_tokens for o in obs if
                            o.type == "GENERATION" and o.usage)
                tokens.append(total)
            except Exception:
                tokens.append(0)
        return tokens


    print("Загрузка данных из Langfuse...")
    client.flush()
    time.sleep(5)  # Даем Langfuse время на индексацию

    history_full = get_tokens_for_traces(client, trace_ids_full)
    history_sum = get_tokens_for_traces(client, trace_ids_sum)

    plt.figure(figsize=(10, 5))
    plt.plot(history_full, label="Full Buffer (Langfuse Data)", marker='o')
    plt.plot(history_sum, label="Summary (Langfuse Data)", marker='x')
    plt.xlabel("Шаг диалога")
    plt.ylabel("Токены (Total)")
    plt.legend()
    plt.show()

    #
    # plt.figure(figsize=(10, 5))
    # plt.plot(history_full, label="Полный буфер")
    # plt.plot(history_sum, label="Сводка + последние")
    # plt.xlabel("Ход диалога")
    # plt.ylabel("Токены (приблиз.)")
    # plt.legend()
    # plt.show()


    # result = app.invoke({"messages": [HumanMessage(content=QUESTION)]}, config=config)
    #
    # for msg in result["messages"]:
    #     msg.pretty_print()
    memory_conn.close()
    if 'handler' in locals():
        try:
            client.flush()
            time.sleep(10)

            trace_id = handler.last_trace_id
            trace_data = client.api.trace.get(trace_id).model_dump_json(indent=1)
            print(trace_data)
            with open("runs/session-03-trace.json", "w") as f:
                f.write(trace_data)
        #    print(graph.get_graph().draw_mermaid())
        except Exception as e:
            print(f"Не удалось выгрузить трейс из Langfuse: {e}")
