import json
import os
import re
import subprocess
from datetime import date, datetime, time, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
import pytest
from dotenv import load_dotenv
from sqlalchemy import delete, select

load_dotenv()

from src.database.session import get_default_session_factory
from src.planner.models import PlannerCase, PlannerRun
from src.planner.service import _embeddings
from src.schedule.models import CalendarEvent, Task


SCENARIOS = json.loads(Path(__file__).with_name("scenarios.json").read_text(encoding="utf-8"))
RUN_ENABLED = os.getenv("RUN_MEMENTO_EVAL") == "1"
MODE = os.getenv("MEMENTO_EVAL_MODE", "memento")
USE_MEMENTO = MODE == "memento"  #direct
API_URL = os.getenv("MEMENTO_API_URL" if USE_MEMENTO else "AGENT_API_URL", "http://localhost:8109" if USE_MEMENTO else "http://localhost:8108").rstrip("/")
API_TOKEN = os.getenv("API_TOKEN", "")

pytestmark = pytest.mark.skipif(
    not RUN_ENABLED, reason="Set RUN_MEMENTO_EVAL=1 to run live LLM scenarios."
)


def _delete_user_rows(session, user_id):
    session.execute(delete(CalendarEvent).where(CalendarEvent.user_id == user_id))
    session.execute(delete(Task).where(Task.user_id == user_id))
    session.execute(delete(PlannerRun).where(PlannerRun.user_id == user_id))
    session.execute(delete(PlannerCase).where(PlannerCase.user_id == user_id))


def _send(path, payload):
    events = []
    with httpx.Client(timeout=360, trust_env=False) as client:
        with client.stream("POST", f"{API_URL}{path}", json=payload,
                           headers={"Authorization": f"Bearer {API_TOKEN}"}) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    if event.get("type") == "error":
                        pytest.fail(event.get("message", "Agent API error"))
                    events.append(event)
    assert any(event.get("type") == "done" for event in events), "Agent stream did not finish"
    return events


def _write_initial_state(session, user_id, scenario):
    for row in scenario["before"]["events"]:
        session.add(CalendarEvent(
            user_id=user_id, event_date=date.fromisoformat(row["date"]),
            start_time=time.fromisoformat(row["start"]), end_time=time.fromisoformat(row["end"]),
            title=row["title"], description="", tags=row.get("tags", []),
        ))
    for row in scenario["before"]["tasks"]:
        session.add(Task(user_id=user_id, title=row["title"], description="",
                         deadline=date.fromisoformat(row["deadline"]), status="pending"))


def _database_snapshot(session, user_id):
    events = session.scalars(select(CalendarEvent).where(
        CalendarEvent.user_id == user_id)).all()
    tasks = session.scalars(select(Task).where(Task.user_id == user_id)).all()
    return {
        "events": sorted(({
            "date": row.event_date.isoformat(), "start": row.start_time.strftime("%H:%M"),
            "end": row.end_time.strftime("%H:%M"), "title": row.title,
            "tags": row.tags or [],
        } for row in events), key=lambda row: (row["date"], row["start"], row["title"])),
        "tasks": sorted(({
            "title": row.title,
            "deadline": row.deadline.isoformat() if row.deadline else None,
            "status": row.status,
        } for row in tasks), key=lambda row: (row["title"], row["deadline"] or "")),
    }


def _prepare_memory(user_id, scenario):
    if not USE_MEMENTO:
        return
    memory = scenario["memory"]
    memory_request = memory.get("request", scenario["request"])
    now = datetime.now(timezone.utc)
    embedding = next(_embeddings().embed([memory_request])).tolist()
    with get_default_session_factory().begin() as session:
        session.add(PlannerCase(
            user_id=user_id,
            thread_id=f"seed-{scenario['id']}",
            task_text=memory_request,
            plan=memory.get("plan", []),
            outcome=memory.get("outcome", "Ожидаемое состояние описано в сценарии."),
            reward=memory.get("reward", 1),
            evidence="test_seed",
            embedding=embedding,
            created_at=now,
            last_activity=now,
        ))


def _git_value(*args):
    try:
        result = subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip()


def _normalize_data(data, expected_template):
    def normalize_rows(actual_rows, expected_rows):
        normalized = []
        for actual in actual_rows:
            expected_match = next((
                expected for expected in expected_rows
                if all(
                    (key == "tags" and set(value).issubset(set(actual.get("tags", []))))
                    or (key != "tags" and actual.get(key) == value)
                    for key, value in expected.items()
                )
            ), None)
            row = actual.copy()
            if expected_match is not None:
                if "tags" not in expected_match:
                    row.pop("tags", None)
                else:
                    # The expected tags are required; agents may also add useful
                    # inferred tags such as "встреча" to the same event.
                    row["tags"] = expected_match["tags"]
            normalized.append(row)
        return normalized

    return {
        "events": normalize_rows(data.get("events", []), expected_template.get("events", [])),
        "tasks": normalize_rows(data.get("tasks", []), expected_template.get("tasks", [])),
    }


def _state_differences(expected, actual, path=""):
    differences = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(expected.keys() | actual.keys()):
            child_path = f"{path}.{key}" if path else key
            if key not in expected:
                differences.append(f"{child_path}: unexpected {actual[key]!r}")
            elif key not in actual:
                differences.append(f"{child_path}: missing (expected {expected[key]!r})")
            else:
                differences.extend(_state_differences(expected[key], actual[key], child_path))
    elif isinstance(expected, list) and isinstance(actual, list):
        unmatched = list(actual)
        missing = []
        for expected_item in expected:
            match_index = next((
                index for index, actual_item in enumerate(unmatched)
                if actual_item == expected_item
            ), None)
            if match_index is None:
                missing.append(expected_item)
            else:
                unmatched.pop(match_index)
        for row in missing:
            differences.append(f"{path}: missing row {row!r}")
        for row in unmatched:
            differences.append(f"{path}: unexpected row {row!r}")
    elif expected != actual:
        differences.append(f"{path}: expected {expected!r}, got {actual!r}")
    return differences


def _confirm_pending_deletions(thread_id, user_id, events):
    """Approve every user confirmation interrupt and collect resumed stream events."""
    all_events = list(events)
    while True:
        interrupt = next((event for event in events if event.get("type") == "interrupt"), None)
        if interrupt is None:
            return all_events
        events = _send(f"/resume/{thread_id}", {
            "user_id": user_id,
            "interrupt_id": interrupt["id"],
            "decision": {"type": "approve"},
        })
        all_events.extend(events)

@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda item: item["id"])
def test_scenario_reaches_expected_database_state(scenario, record_property):
    assert API_TOKEN, "API_TOKEN is required"
    assert MODE in {"memento", "direct"}, "MEMENTO_EVAL_MODE must be memento or direct"
    assert os.getenv("AGENT_LONG_TERM_MEMORY_ENABLED", "").lower() in {"0", "false", "no", "off"}, (
        "Disable the agent's separate long-term memory for this comparison"
    )

    user_id = f"scenario-{MODE}-{scenario['id']}"
    thread_id = f"scenario-{scenario['id']}-{uuid4().hex[:8]}"
    session_factory = get_default_session_factory()
    record_property("scenario_id", scenario["id"])
    record_property("eval_user_id", user_id)
    record_property("eval_thread_id", thread_id)
    record_property("git_commit", os.getenv("EVAL_GIT_COMMIT") or _git_value("rev-parse", "HEAD"))
    record_property("git_worktree_dirty", bool(_git_value("status", "--porcelain")))

    with session_factory.begin() as session:
        _delete_user_rows(session, user_id)
        _write_initial_state(session, user_id, scenario)

    _prepare_memory(user_id, scenario)
    print("Отправка запроса...")
    started = perf_counter()
    events = _send(f"/chat/{thread_id}", {"user_id": user_id, "text": scenario["request"]})
    events = _confirm_pending_deletions(thread_id, user_id, events)
    duration_seconds = perf_counter() - started
    print("Обработка результата...")
    answer = "".join(event.get("text", "") for event in events if event.get("type") == "text")
    normalized_answer = re.sub(
        r"(?<!\d)(\d{1,2}):([0-5]\d)",
        lambda match: f"{int(match.group(1)):02d}:{match.group(2)}",
        answer,
    )
    for expected_text in scenario.get("answer_contains", []):
        assert expected_text.casefold() in normalized_answer.casefold(), (
            f"Response for {scenario['id']} did not include {expected_text!r}: {answer!r}"
        )

    trace_urls = [
        event["url"] for event in events if event.get("type") == "trace" and event.get("url")
    ]
    record_property("trace_urls", json.dumps(trace_urls))
    if os.getenv("REQUIRE_LANGFUSE_TRACE") == "1":
        assert trace_urls, "No Langfuse trace URL returned; verify Langfuse configuration"
    usage = next((event for event in events if event.get("type") == ("planner_usage" if USE_MEMENTO else "usage")), {})
    total_tokens = int(usage.get("total_tokens", 0) or 0)
    executor_tokens = int(usage.get("executor_tokens", 0) or 0) if USE_MEMENTO else total_tokens
    planner_tokens = total_tokens if USE_MEMENTO else 0
    record_property("total_llm_tokens", planner_tokens + executor_tokens)
    record_property("planner_tokens", planner_tokens)
    record_property("executor_tokens", executor_tokens)
    executor_tools = int(usage.get("executor_tools", 0) or 0) if USE_MEMENTO else sum(
        event.get("type") == "tool_result" for event in events
    )
    record_property("executor_tools", executor_tools)
    record_property("duration_seconds", round(duration_seconds, 3))
    reported_retrieved_cases = usage.get("retrieved_cases") if USE_MEMENTO else 0
    retrieved_cases = (
        int(reported_retrieved_cases or 0) if reported_retrieved_cases is not None else None
    )
    record_property(
        "retrieved_cases",
        retrieved_cases if retrieved_cases is not None else "not_reported_by_api",
    )
    if USE_MEMENTO and retrieved_cases is not None:
        assert retrieved_cases > 0, "Memento mode did not retrieve the seeded case"

    with session_factory() as session:
        actual = _database_snapshot(session, user_id)
    normalized_actual = _normalize_data(actual, scenario["after"])
    expected_state = {
        "events": scenario["after"].get("events", []),
        "tasks": scenario["after"].get("tasks", []),
    }
    differences = _state_differences(expected_state, normalized_actual)
    assert not differences, (
        f"Database state differs for {scenario['id']}:\n- " + "\n- ".join(differences[:20])
        + (f"\n... and {len(differences) - 20} more differences" if len(differences) > 20 else "")
    )
