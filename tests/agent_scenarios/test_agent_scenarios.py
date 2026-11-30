import os
from datetime import date, time

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.database.base import Base
from src.schedule.models import CalendarEvent, Task


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_AGENT_SCENARIOS") != "1",
    reason="Set RUN_AGENT_SCENARIOS=1 to run LLM-backed scenarios (uses API credits).",
)


@pytest.fixture
def scenario_context(monkeypatch):
    # LangGraph runs tools in worker threads; share this in-memory DB connection.
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    from src.agent import tasks, runtime

    monkeypatch.setattr(tasks, "get_default_session_factory", lambda: session_factory)
    graph = runtime.create_graph(checkpointer=InMemorySaver())
    yield graph, session_factory
    engine.dispose()


def run_scenario(graph, prompt: str, scenario_id: str):
    result = graph.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        {"configurable": {"thread_id": scenario_id, "user_id": scenario_id}},
    )
    messages = result["messages"]
    tool_names = [message.name for message in messages if getattr(message, "name", None)]
    answer = str(messages[-1].content)
    assert answer.strip(), "Agent returned an empty answer"
    return tool_names, answer


def test_agent_creates_task_with_requested_deadline(scenario_context):
    graph, session_factory = scenario_context
    tools, _ = run_scenario(
        graph,
        "Создай задачу 'Подготовить демо проекта' с дедлайном 2027-03-15.",
        "scenario-create-task",
    )

    with session_factory() as session:
        tasks = list(session.scalars(select(Task)))
    assert len(tasks) == 1
    assert tasks[0].title == "Подготовить демо проекта"
    assert tasks[0].deadline == date(2027, 3, 15)
    assert "task_create" in tools


def test_agent_adds_event_to_requested_free_time(scenario_context):
    graph, session_factory = scenario_context

    tools, _ = run_scenario(
        graph,
        "Запиши встречу 'Обсуждение проекта' 15 марта 2027 года с 14:00 до 14:30.",
        "scenario-add-event",
    )

    with session_factory() as session:
        events = list(session.scalars(select(CalendarEvent)))
    assert len(events) == 1
    assert events[0].title == "Обсуждение проекта"
    assert events[0].event_date == date(2027, 3, 15)
    assert events[0].start_time == time(14, 0)
    assert events[0].end_time == time(14, 30)
    assert "calendar_add_event" in tools
