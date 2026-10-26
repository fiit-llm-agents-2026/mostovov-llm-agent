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
    calendar_add_event, task_create, task_list, LoggingToolNode
)

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver


load_dotenv()

PROMPT = "Ты мой личный агент для составления и чтения расписания, составления заметок, назначения задач и встреч."
TOOLS = [calendar_search_schedule, calendar_get_event_details, calendar_add_event, task_create, task_list]
TOOL_NODE = LoggingToolNode(TOOLS)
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

model = chat_model("cheap")


def call_model(state: AgentState):
    prompt = [SystemMessage(content=PROMPT)]

    if state.get("summary"):
        prompt.append(SystemMessage(content=f"Кратко о предыдущем разговоре: {state['summary']}"))

    prompt.extend(state["messages"])

    response = model.invoke(prompt)
    return {"messages": [response]}

def summarize_conversation(state: AgentState):
    summary_prompt = (state["messages"] +
                      [SystemMessage(content="Сделай краткое изложение этого диалога.")])
    summary_response = model.invoke(summary_prompt)

    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]

    return {"summary": summary_response.content, "messages": delete_messages}

def should_continue(state: AgentState):
    if state["messages"][-1].tool_calls:
        return "tools"
    return "summarize" if len(state["messages"]) > SUMMARIZE_AFTER else END

def create_graph(use_summary=False):
    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_node("tools", TOOL_NODE)
    if use_summary:
        builder.add_node("summarize", summarize_conversation)
        builder.add_edge("summarize", END)
    else:
        builder.add_edge("model", END)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", should_continue)
    builder.add_edge("tools", "model")

    conn = sqlite3.connect("tickets.db", check_same_thread=False)
    return builder.compile(checkpointer=SqliteSaver(conn))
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


def generate_messages():
    messages = []
    for i in range(7):
        messages.append(
            f"Запомни: мой любимый цвет номер {i} — это оттенок {1000 + i * 3 - 7 * i + 987 - i ** 2}. Это важный факт.")

    # for i in range(0):
    #     messages.append(f"Просто общаемся, не обращай внимание, ход диалога номер {30 + i}")

    messages.append("Какой у меня был любимый цвет под номером 5?")
    messages.append("А под номером 2?")
    return messages


from langchain_core.callbacks import BaseCallbackHandler


class PersistentTokenCounter(BaseCallbackHandler):
    def __init__(self, label):
        self.label = label
        self.total_tokens_in_run = 0

    def on_llm_end(self, response, **kwargs):
        if response.llm_output and "token_usage" in response.llm_output:
            tokens = response.llm_output["token_usage"].get("total_tokens", 0)
            self.total_tokens_in_run += tokens
            # Можно вывести, чтобы видеть активность
            print(f"  [LLM {self.label}] +{tokens} токенов")

    def reset(self):
        self.total_tokens_in_run = 0

if __name__ == "__main__":
    thread_id = "test-session-001"
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 8
    }
   # QUESTION = "Что у меня запланировано на 2026-10-08? Расскажи подробно про самую первую пару этого дня."
    QUESTION = "Мне поставили пару на 2026-10-07 на 12:50 полтора часа - запиши её в календарь, также на эту пару задали домашнее задание - настроить среду компьютера. Запиши это в мои задачи, дедлайн поставь время начала пары."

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


    counter_full = PersistentTokenCounter("Полный буфер")
    counter_sum = PersistentTokenCounter("Сводка + последние")

    full_app = create_graph(use_summary=False)
    sum_app = create_graph(use_summary=True)

    trace_ids_full = []
    trace_ids_sum = []
    for i, msg_content in enumerate(generate_messages()):
        # config["configurable"] = {"thread_id": "test-session-full-1"}
        # res_full = full_app.invoke(
        #     {"messages": [HumanMessage(content=msg_content)]}, config=config)
        # trace_ids_full.append(handler.last_trace_id)
        # last_msg = res_full["messages"][-1]
        # print(f"Агент full: {getattr(last_msg, 'content', 'No content')}")

        # Запуск Sum
        config["configurable"] = {"thread_id": "test-session-sum-1"}
        res_sum = sum_app.invoke(
            {"messages": [HumanMessage(content=msg_content)]}, config=config)
        trace_ids_sum.append(handler.last_trace_id)
        last_msg = res_sum["messages"][-1]
        print(f"Агент with sum: {getattr(last_msg, 'content', 'No content')}")

        time.sleep(2)  # Бережем API

        #
        # print(f"\n{'=' * 20} Шаг {i + 1} {'=' * 20}")
        # print(f"Пользователь: {msg_content}")
        #
        # for app, label, counter in [(full_app, "Full", counter_full),
        #                             (sum_app, "Sum", counter_sum)]:
        #     counter.reset()
        #     try:
        #         result = app.invoke(
        #             {"messages": [HumanMessage(content=msg_content)]},
        #             config={**config, "callbacks": [handler, counter]}
        #         )
        #
        #         # Вывод последнего ответа агента
        #         last_msg = result["messages"][-1]
        #         print(
        #             f"[{label}] Агент: {getattr(last_msg, 'content', 'No content')}")
        #
        #         if label == "Full":
        #             history_full.append(counter.total_tokens_in_run)
        #         else:
        #             history_sum.append(counter.total_tokens_in_run)
        #
        #         # Пауза, чтобы не долбить API
        #         time.sleep(1.5)
        #
        #     except Exception as e:
        #         print(f"Ошибка на шаге {i + 1} ({label}): {e}")
        #         # Добавляем 0, чтобы списки не разъехались по длине
        #         if label == "Full":
        #             history_full.append(0)
        #         else:
        #             history_sum.append(0)
        #         time.sleep(5)  # Ждем дольше при ошибке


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
