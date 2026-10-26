import os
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
    return "summarize" if len(state["messages"]) > 8 else END


builder = StateGraph(AgentState)
builder.add_node("model", call_model)
builder.add_node("tools", TOOL_NODE)
builder.add_node("summarize", summarize_conversation)

builder.add_edge(START, "model")
builder.add_conditional_edges("model", should_continue)
builder.add_edge("tools", "model")
builder.add_edge("summarize", END)

conn = sqlite3.connect("tickets.db", check_same_thread=False)
app = builder.compile(checkpointer=InMemorySaver())


def run_chat(user_input: str, thread_id: str, config):
    print(f"\n--- Разговор: {thread_id} ---")
    config["configurable"] = {"thread_id": thread_id}

    result = app.invoke({"messages": [HumanMessage(content=user_input)]},
                        config=config)

    print(f"Ответ агента: {result['messages'][-1].content}")
    snapshot = app.get_state(config)
    print(f"Количество сообщений в истории для {thread_id}: {len(snapshot.values['messages'])}")

if __name__ == "__main__":
    USE_SQLITE = True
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
    run_chat("Меня зовут Дима, я учусь в университете.", "thread-1", config)
    run_chat("Привет! Как меня зовут?", "thread-2", config)
    run_chat("Как меня зовут?", "thread-1", config)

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
