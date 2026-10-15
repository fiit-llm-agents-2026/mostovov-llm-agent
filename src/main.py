import os
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from schedule.calendar_service import CalendarService
from langchain.agents import create_agent
from langgraph.prebuilt import ToolNode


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

json_path = os.path.join(os.path.dirname(__file__), "schedule/schedule.json")
cal_service = CalendarService(json_path)

@tool
def search_schedule(query: str) -> str:
    """
    Ищет события в расписании по ключевому слову, дате (формат ГГГГ-ММ-ДД)
    или названию (например, '2026-10-08' или 'Unix').
    Возвращает список ID и краткую информацию о событиях.
    """
    return cal_service.find_events(query)

@tool
def get_event_details(event_id: str) -> str:
    """
    Возвращает детальную информацию о событии (время начала/окончания,
    описание и теги) по строгому ID события, полученному из инструмента search_schedule.
    """
    return cal_service.get_event_details(event_id)

TOOLS = [search_schedule, get_event_details]

model = chat_model("cheap")
agent = create_agent(model, TOOLS, system_prompt=PROMPT)

if __name__ == "__main__":
    QUESTION = "Что у меня запланировано на 2026-10-08? Расскажи подробно про самую первую пару этого дня."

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

    result = agent.invoke(
        {"messages": [{"role": "user", "content": QUESTION}]},
        config=config
    )

    for msg in result["messages"]:
        msg.pretty_print()

#    print(graph.get_graph().draw_mermaid())
