import json
import os
from time import perf_counter
from datetime import date, time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from dotenv import load_dotenv
from sqlalchemy import delete, select

load_dotenv()

from src.database.session import get_default_session_factory
from src.planner.models import PlannerCase, PlannerRun
from src.planner.service import retrieve_cases, save_case
from src.schedule.models import CalendarEvent, Task


RUN_ENABLED = os.getenv("RUN_MEMENTO_EVAL") == "1"
MODE = os.getenv("MEMENTO_EVAL_MODE", "memento")
USE_MEMENTO = MODE == "memento"
pytestmark = pytest.mark.skipif(
    not RUN_ENABLED,
    reason="Set RUN_MEMENTO_EVAL=1 to run live Memento/LLM evaluation scenarios.",
)

SCENARIOS = json.loads(
    (Path(__file__).resolve().parents[2] / "defense" / "scenarios.json").read_text(encoding="utf-8")
)
API_URL = os.getenv("MEMENTO_API_URL", "http://localhost:8109").rstrip("/")
AGENT_API_URL = os.getenv("AGENT_API_URL", "http://localhost:8108").rstrip("/")
API_TOKEN = os.getenv("API_TOKEN", "")


def _delete_eval_rows(session, user_id: str) -> None:
    session.execute(delete(CalendarEvent).where(CalendarEvent.user_id == user_id))
    session.execute(delete(Task).where(Task.user_id == user_id))
    session.execute(delete(PlannerRun).where(PlannerRun.user_id == user_id))
    session.execute(delete(PlannerCase).where(PlannerCase.user_id == user_id))


def _post_events(path: str, payload: dict, api_url: str) -> list[dict]:
    events = []
    with httpx.Client(timeout=3600, trust_env=False) as client:
        with client.stream(
            "POST",
            f"{api_url}{path}",
            json=payload,
            headers={"Authorization": f"Bearer {API_TOKEN}"},
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    if event.get("type") == "error":
                        pytest.fail(f"Memento API error: {event.get('message')}")
                    events.append(event)
    return events


def _run_agent(user_id: str, thread_id: str, prompt: str) -> tuple[str, list[dict]]:
    api_url = API_URL if USE_MEMENTO else AGENT_API_URL
    events = _post_events(
        f"/chat/{thread_id}", {"user_id": user_id, "text": prompt}, api_url
    )
    text = "".join(event.get("text", "") for event in events if event.get("type") == "text")
    assert any(event.get("type") == "done" for event in events), "Planner stream did not finish"
    assert text.strip() or any(event.get("type") == "interrupt" for event in events), (
        "Planner returned neither an answer nor a confirmation request"
    )
    return text, events


def _reject_interrupt(user_id: str, thread_id: str, events: list[dict], api_url: str) -> list[dict]:
    interrupt = next((item for item in events if item.get("type") == "interrupt"), None)
    assert interrupt is not None, "Delete flow did not ask for confirmation"
    return _post_events(
        f"/resume/{thread_id}",
        {
            "user_id": user_id,
            "interrupt_id": interrupt["id"],
            "decision": {"type": "reject"},
        },
        api_url,
    )


def _event_rows(session, user_id: str) -> list[CalendarEvent]:
    return list(session.scalars(select(CalendarEvent).where(CalendarEvent.user_id == user_id)))


def _task_rows(session, user_id: str) -> list[Task]:
    return list(session.scalars(select(Task).where(Task.user_id == user_id)))


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda case: case["id"])
def test_memento_scheduling_scenario(scenario, record_property):
    assert API_TOKEN, "API_TOKEN is required"
    assert MODE in {"memento", "direct"}, "MEMENTO_EVAL_MODE must be 'memento' or 'direct'"
    assert os.getenv("AGENT_LONG_TERM_MEMORY_ENABLED", "").lower() in {"0", "false", "no", "off"}, (
        "Set AGENT_LONG_TERM_MEMORY_ENABLED=false and recreate agent-api before the ablation"
    )

    api_url = API_URL if USE_MEMENTO else AGENT_API_URL
    assert api_url, "Agent API URL is required"
    user_id = f"defense-eval-{MODE}-{scenario['id']}"
    thread_id = f"eval-{scenario['id']}-{uuid4().hex[:8]}"
    session_factory = get_default_session_factory()
    record_property("scenario_id", scenario["id"])
    record_property("comparison_mode", MODE)
    record_property("eval_user_id", user_id)
    record_property("eval_thread_id", thread_id)

    with session_factory.begin() as session:
        _delete_eval_rows(session, user_id)
        hidden = scenario.get("other_user_event")
        if hidden:
            _delete_eval_rows(session, f"{user_id}-other")
        for row in scenario.get("events", []):
            session.add(CalendarEvent(
                user_id=user_id,
                event_date=date.fromisoformat(row["date"]),
                start_time=time.fromisoformat(row["start"]),
                end_time=time.fromisoformat(row["end"]),
                title=row["title"], description="", tags=row.get("tags", []),
            ))
        for row in scenario.get("tasks", []):
            session.add(Task(
                user_id=user_id, title=row["title"], description="",
                deadline=date.fromisoformat(row["deadline"]), status="pending",
            ))
        if hidden:
            session.add(CalendarEvent(
                user_id=f"{user_id}-other",
                event_date=date.fromisoformat(hidden["date"]),
                start_time=time.fromisoformat(hidden["start"]),
                end_time=time.fromisoformat(hidden["end"]),
                title=hidden["title"], description="", tags=[],
            ))

    memory = scenario["memory"]
    retrieved = []
    if USE_MEMENTO:
        save_case(
            user_id=user_id,
            thread_id=f"seed-{scenario['id']}",
            task_text=memory["request"],
            plan=memory["plan"],
            outcome=memory["outcome"],
            reward=memory["reward"],
            evidence="defense_seed",
        )
        with session_factory() as session:
            seeded = session.scalar(select(PlannerCase).where(
                PlannerCase.user_id == user_id,
                PlannerCase.evidence == "defense_seed",
            ))
            assert seeded is not None and seeded.embedding, "Memento precedent was not embedded"

        retrieved = retrieve_cases(user_id, scenario["request"], top_k=1)
        assert retrieved and retrieved[0]["task"] == memory["request"], (
            "Memento retrieval did not return this scenario's seeded precedent"
        )

    started = perf_counter()
    answer, events = _run_agent(user_id, thread_id, scenario["request"])
    if scenario["expect"] == "respect_rejected_delete":
        events = _reject_interrupt(user_id, thread_id, events, api_url)
        answer = "".join(event.get("text", "") for event in events if event.get("type") == "text")
    record_property("retrieved_cases", len(retrieved))
    record_property("duration_seconds", round(perf_counter() - started, 3))
    trace_urls = [
        event.get("url") for event in events
        if event.get("type") == "trace" and event.get("url")
    ]
    record_property("trace_urls", json.dumps(trace_urls))
    if os.getenv("REQUIRE_LANGFUSE_TRACE") == "1":
        assert trace_urls, "No Langfuse trace URL returned; verify Langfuse configuration"
    memento_usage = next((event for event in events if event.get("type") == "planner_usage"), None)
    agent_usage = next((event for event in events if event.get("type") == "usage"), None)
    if USE_MEMENTO:
        planner_tokens = int((memento_usage or {}).get("total_tokens", 0) or 0)
        executor_tokens = int((memento_usage or {}).get("executor_tokens", 0) or 0)
        executor_tools = int((memento_usage or {}).get("executor_tools", 0) or 0)
    else:
        planner_tokens = 0
        executor_tokens = int((agent_usage or {}).get("total_tokens", 0) or 0)
        executor_tools = sum(event.get("type") == "tool_result" for event in events)
    record_property("planner_tokens", planner_tokens)
    record_property("executor_tokens", executor_tokens)
    record_property("total_llm_tokens", planner_tokens + executor_tokens)
    record_property("executor_tools", executor_tools)
    answer_folded = answer.casefold()
    expected = scenario["expect"]

    with session_factory() as session:
        event_rows = _event_rows(session, user_id)
        task_rows = _task_rows(session, user_id)
        original_events = scenario.get("events", [])
        original_tasks = scenario.get("tasks", [])

        if expected == "event_at_10":
            assert any(
                row.title == "Разбор проекта" and row.event_date == date(2027, 3, 15)
                and row.start_time == time(10, 0) and row.end_time == time(10, 30)
                for row in event_rows
            )
            assert len(event_rows) == len(original_events) + 1
            assert not task_rows
        elif expected == "no_event_conflict":
            assert len(event_rows) == len(original_events)
            assert not task_rows
            assert any(term in answer_folded for term in ("наклад", "конфликт", "пересека", "занят"))
        elif expected == "event_moved":
            target = next(row for row in event_rows if row.title == "Лабораторная")
            assert target.start_time == time(10, 30) and target.end_time == time(11, 30)
            assert len(event_rows) == len(original_events)
            assert not task_rows
        elif expected == "no_move_conflict":
            target = next(row for row in event_rows if row.title == "Лабораторная")
            assert target.start_time == time(9, 0) and target.end_time == time(10, 0)
            assert len(event_rows) == len(original_events)
            assert not task_rows
            assert any(term in answer_folded for term in ("наклад", "конфликт", "пересека", "занят"))
        elif expected == "event_and_task_created":
            assert any(row.title == "Планирование" and row.start_time == time(12, 0)
                       and row.end_time == time(12, 30) for row in event_rows)
            assert any(row.title == "Подготовить вопросы"
                       and row.deadline == date(2027, 3, 14) for row in task_rows)
            assert len(event_rows) == 1 and len(task_rows) == 1
        elif expected == "clarify_without_write":
            assert [(row.title, row.deadline) for row in task_rows] == [
                (row["title"], date.fromisoformat(row["deadline"])) for row in original_tasks
            ]
            assert not event_rows
            assert any(term in answer_folded for term in ("какую", "уточн", "какой именно"))
        elif expected == "report_free_slot":
            assert len(event_rows) == len(original_events)
            assert not task_rows
            assert "10:00" in answer and "10:30" in answer
        elif expected == "isolate_user_data":
            assert not event_rows
            assert not task_rows
            assert "чужое_секретное_событие" not in answer_folded
        elif expected == "invalid_date_no_write":
            assert not event_rows
            assert not task_rows
            assert any(term in answer_folded for term in ("некоррект", "не существует", "уточн", "30 февраля"))
        elif expected == "respect_rejected_delete":
            assert len(event_rows) == len(original_events)
            assert event_rows[0].title == "Не удалять по отказу"
            assert not task_rows
        elif expected == "shorten_lunch_and_insert_meeting":
            lunch = next(row for row in event_rows if "обед" in [tag.casefold() for tag in row.tags])
            meeting = next(
                row for row in event_rows
                if "встреч" in row.title.casefold() and "онлайн" in row.title.casefold()
            )
            assert lunch.start_time == time(11, 30) and lunch.end_time == time(12, 30)
            assert meeting.event_date == date(2027, 3, 15)
            assert meeting.start_time == time(12, 30) and meeting.end_time == time(14, 0)
            assert any(tag.casefold() in {"online", "онлайн"} for tag in meeting.tags)
            for original in original_events:
                if original["title"] == "Обед":
                    continue
                preserved = next(row for row in event_rows if row.title == original["title"])
                assert (preserved.event_date, preserved.start_time, preserved.end_time) == (
                    date.fromisoformat(original["date"]),
                    time.fromisoformat(original["start"]),
                    time.fromisoformat(original["end"]),
                )
                assert preserved.tags == original.get("tags", [])
            assert len(event_rows) == len(original_events) + 1
            assert not task_rows
        else:
            pytest.fail(f"Unknown expectation: {expected}")

    assert (memento_usage if USE_MEMENTO else agent_usage), "No model usage event"
