"""Memento-style case retrieval and meta-planning over the existing agent API."""

import json
import logging
import math
import os
import re
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import httpx
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import or_, select
from sqlalchemy import update

from src.database.session import get_default_session_factory, session_scope
from src.planner.models import PlannerCase, PlannerRun

logger = logging.getLogger("app.planner")
_MODEL = None
_EMBEDDINGS = None

PLANNER_SYSTEM = """Ты — мета-планировщик личного календарного агента. Составляй компактный план из конкретных подзадач для существующего агента-исполнителя. Обычно достаточно одной подзадачи; не возвращай больше трёх.
Учитывай похожие успешные и неуспешные случаи, но проверяй их применимость к текущему расписанию. У случая без reward нет оценки успешности: пользователь сохранил его как контекст, но это не означает, что план был успешным. Не выдумывай факты о календаре: исполнитель проверит их инструментами. Не пересказывай запрос пользователя в описании подзадачи. Не создавай подзадачи ради разбивки.
Запросы о личном расписании, задачах и изменениях всегда передавай исполнителю как подзадачи; не отвечай на них напрямую. Финальный ответ без вызова исполнителя допустим только для приветствия или другого простого сообщения без данных пользователя.
После получения результата исполнителя не повторяй выполненный поиск или действие. Добавляй подзадачу повторно только если результат прямо показывает, что необходимое действие не выполнено и требуется конкретный следующий шаг. Не разбивай задачу на повторные формулировки одного действия.
Ответ всегда должен быть одним JSON-объектом без Markdown: либо {"plan":[{"id":1,"description":"..."}]}, либо {"final_answer":"..."}. После результата исполнителя финальный ответ должен содержать только итог и важные детали, обычно 1–3 коротких предложения. Не перечисляй лишние находки и не предлагай дополнительные услуги."""
PLANNER_FINAL_PROMPT = """Ты формируешь outcome-прецедент для долговременной памяти, а не ответ пользователю.
Ответь кратко: обычно 1–2 коротких предложения. Укажи план того, как выполнялась задача: какие инструменты и в какой последовательности вызывались, какие результаты они получили и как эти результаты повлияли на решение. Можешь указать основные тонкие места или неудачные попытки.
Не пересказывай каждый шаг поиска; опиши полезный для будущего планировщика прецедент. Не перечисляй похожие записи и не предлагай дополнительную помощь. Используй только данные из запроса, плана, результатов исполнителя и инструментов. Верни обычный связный текст, не JSON."""

def _model():
    global _MODEL
    if _MODEL is None:
        name = os.environ["MODEL_CHEAP"]
        key = os.environ["LLM_API_KEY"]
        kwargs: dict[str, Any] = {"timeout": 120, "max_tokens": 1200}
        reasoning_effort = os.getenv("LLM_REASONING_EFFORT")
        if reasoning_effort and "@reasoning_effort=" in name:
            logger.warning(
                "Ignoring LLM_REASONING_EFFORT because MODEL_CHEAP already sets it in the model alias"
            )
        elif reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if os.getenv("LLM_PROVIDER", "openai_compat") == "google_genai":
            _MODEL = init_chat_model(f"google_genai:{name}", api_key=key, **kwargs)
        else:
            _MODEL = init_chat_model(
                f"openai:{name}", api_key=key,
                base_url=os.environ["LLM_BASE_URL"], **kwargs,
            )
    return _MODEL


def _embeddings():
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = OpenAIEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small"),
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.environ["LLM_BASE_URL"],
            check_embedding_ctx_length=False,
            request_timeout=60,
            max_retries=2,
        )
    return _EMBEDDINGS


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    return dot / (norm_left * norm_right) if norm_left and norm_right else 0.0


def retrieve_cases(user_id: str, task_text: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Retrieve only labeled cases belonging to this user."""
    factory = get_default_session_factory()
    with session_scope(factory) as session:
        rows = session.scalars(
            select(PlannerCase).where(
                PlannerCase.user_id == user_id,
                or_(PlannerCase.reward.is_not(None), PlannerCase.evidence == "user_saved"),
            )
        ).all()
        candidates = [(row.task_text, row.plan, row.outcome, row.reward, row.embedding) for row in rows]
    if not candidates:
        return []
    if not any(embedding for *_, embedding in candidates):
        return []
    query_vector = _embeddings().embed_query(task_text)
    scored = [
        (_cosine(query_vector, embedding or []), task, plan, outcome, reward)
        for task, plan, outcome, reward, embedding in candidates if embedding
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {
            "task": task,
            "plan": plan,
            "outcome": outcome,
            "reward": reward,
            "similarity": round(score, 4),
        }
        for score, task, plan, outcome, reward in scored[:top_k]
    ]


def save_case(
    user_id: str, thread_id: str, task_text: str, plan: list[dict[str, Any]],
    outcome: str, reward: int | None, evidence: str,
) -> None:
    """Store a case; only labeled cases are eligible for future retrieval."""
    try:
        vector = _embeddings().embed_query(task_text)
    except Exception:
        logger.exception("Could not embed planner case; saving without vector")
        vector = None
    now = datetime.now(timezone.utc)
    with session_scope(get_default_session_factory()) as session:
        session.add(PlannerCase(
            user_id=user_id,
            thread_id=thread_id,
            task_text=task_text,
            plan=plan,
            outcome=outcome,
            reward=reward,
            evidence=evidence,
            embedding=vector,
            created_at=now,
            last_activity=now,
        ))


def touch_pending_cases(user_id: str, thread_id: str) -> None:
    with session_scope(get_default_session_factory()) as session:
        session.execute(
            update(PlannerCase)
            .where(
                PlannerCase.user_id == user_id,
                PlannerCase.thread_id == thread_id,
                PlannerCase.reward.is_(None),
                PlannerCase.evidence == "pending_success",
            )
            .values(last_activity=datetime.now(timezone.utc))
        )


def mark_user_corrections(user_id: str, thread_id: str, text: str) -> None:
    correction = re.search(
        r"\b(нет|неверно|неправильно|ошиб\w*|отмени|откат\w*|переделай|не то|не так|не нужно|wrong|incorrect|cancel|undo)\b",
        text,
        flags=re.IGNORECASE,
    )
    if not correction:
        return
    with session_scope(get_default_session_factory()) as session:
        session.execute(
            update(PlannerCase)
            .where(
                PlannerCase.user_id == user_id,
                PlannerCase.thread_id == thread_id,
                PlannerCase.reward.is_(None),
                PlannerCase.evidence == "pending_success",
            )
            .values(
                reward=0,
                evidence="user_correction",
                last_activity=datetime.now(timezone.utc),
            )
        )


def close_idle_cases(idle_seconds: int) -> int:
    """Promote observed successful mutations after the conversation goes idle."""
    cutoff = datetime.now(timezone.utc).timestamp() - idle_seconds
    cutoff_time = datetime.fromtimestamp(cutoff, timezone.utc)
    with session_scope(get_default_session_factory()) as session:
        result = session.execute(
            update(PlannerCase)
            .where(
                PlannerCase.reward.is_(None),
                PlannerCase.evidence == "pending_success",
                PlannerCase.last_activity < cutoff_time,
            )
            .values(reward=1, evidence="executor_success_after_idle")
        )
        return result.rowcount or 0


def _parse_json(content: Any) -> dict[str, Any]:
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    text = str(content or "").strip()
    decoder = json.JSONDecoder()
    for offset, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        plan = value.get("plan")
        if (
            isinstance(plan, list)
            and plan
            and all(isinstance(item, dict) and str(item.get("description", "")).strip() for item in plan)
            and "final_answer" not in value
        ):
            return value
        final_answer = value.get("final_answer")
        if isinstance(final_answer, str) and final_answer.strip() and "plan" not in value:
            return value
    raise ValueError("Planner returned invalid JSON")


def _content_text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return str(content or "")


def _repair_messages(request: str, invalid_output: Any, cases: list[dict[str, Any]], history: list[dict[str, str]]):
    system = (
        "Предыдущий ответ не соответствовал формату. Исправь только формат и верни ровно один JSON-объект, "
        'без Markdown: либо {"plan":[{"id":1,"description":"..."}]}, либо '
        '{"final_answer":"..."}. Сохрани намерение исходного запроса; не выдумывай факты и не добавляй '
        "уже выполненные действия повторно. Для запроса о расписании или задаче передай работу исполнителю."
    )
    payload = {
        "original_request": request,
        "invalid_previous_output": _content_text(invalid_output)[:5000],
        "similar_memento_cases": cases[:3],
        "completed_executor_steps": history[-5:],
    }
    return [SystemMessage(content=system), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]


async def _invoke_planner(messages: list[Any], user_id: str, thread_id: str, purpose: str = "planning"):
    model_name = os.getenv("MODEL_CHEAP", "<missing MODEL_CHEAP>")
    provider = os.getenv("LLM_PROVIDER", "openai_compat")
    base_url = os.getenv("LLM_BASE_URL", "Google GenAI") if provider != "google_genai" else "Google GenAI"
    logger.info(
        "Memento meta-planner model call started purpose=%s user=%s thread=%s provider=%s model=%s endpoint=%s",
        purpose, user_id, thread_id, provider, model_name, base_url,
    )
    config: dict[str, Any] = {
        "run_name": f"memento/{purpose}",
        "metadata": {
            "langfuse_session_id": f"{user_id}:{thread_id}",
            "langfuse_user_id": user_id,
            "langfuse_tags": ["memento", "planner", purpose],
        },
    }
    handler = None
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        config["callbacks"] = [handler]
    try:
        response = await _model().ainvoke(messages, config=config)
    except Exception:
        logger.exception(
            "Memento meta-planner model call failed purpose=%s user=%s thread=%s provider=%s model=%s endpoint=%s",
            purpose, user_id, thread_id, provider, model_name, base_url,
        )
        raise
    usage = getattr(response, "usage_metadata", None) or {}
    logger.info(
        "Memento meta-planner model call completed purpose=%s user=%s thread=%s input_tokens=%s output_tokens=%s total_tokens=%s",
        purpose, user_id, thread_id, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
        usage.get("total_tokens", 0),
    )
    trace_urls = []
    trace_id = getattr(handler, "last_trace_id", None) if handler else None
    if trace_id:
        from langfuse import get_client

        trace_urls.append(get_client().get_trace_url(trace_id=trace_id))
    return response, trace_urls


async def _agent_request(
    path: str, thread_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    base_url = os.getenv("AGENT_API_URL", "http://agent-api:8000").rstrip("/")
    token = os.getenv("API_TOKEN", "")
    answer: list[str] = []
    interrupts: list[dict[str, Any]] = []
    tool_events: list[dict[str, Any]] = []
    trace_urls: list[str] = []
    executor_tokens = 0
    logger.info("Memento executor request started path=%s thread=%s endpoint=%s", path, thread_id, base_url)
    async with httpx.AsyncClient(timeout=240, trust_env=False) as client:
        async with client.stream(
            "POST", f"{base_url}/{path}/{thread_id}", json=payload,
            headers={"Authorization": f"Bearer {token}"},
        ) as response:
            logger.info("Memento executor HTTP response status=%s thread=%s", response.status_code, thread_id)
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                if event["type"] == "text":
                    answer.append(event.get("text", ""))
                elif event["type"] == "interrupt":
                    interrupts.append(event)
                elif event["type"] == "tool_result":
                    tool_events.append(event)
                    logger.info(
                        "Memento executor tool completed thread=%s tool=%s status=%s",
                        thread_id, event.get("name"), event.get("status"),
                    )
                elif event["type"] == "trace":
                    if event.get("url"):
                        trace_urls.append(event["url"])
                elif event["type"] == "usage":
                    executor_tokens += int(event.get("total_tokens", 0) or 0)
                elif event["type"] == "error":
                    logger.error("Memento executor returned error thread=%s message=%s", thread_id, event.get("message"))
                    raise RuntimeError(event.get("message", "Agent executor failed"))
    logger.info(
        "Memento executor request completed thread=%s tool_count=%d total_tokens=%d interrupted=%s",
        thread_id, len(tool_events), executor_tokens, bool(interrupts),
    )
    return {
        "text": "".join(answer), "interrupts": interrupts, "tools": tool_events,
        "trace_urls": trace_urls, "executor_tokens": executor_tokens,
    }


async def _delete_agent_thread(user_id: str, thread_id: str) -> None:
    base_url = os.getenv("AGENT_API_URL", "http://agent-api:8000").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.delete(
                f"{base_url}/thread/{thread_id}", params={"user_id": user_id},
                headers={"Authorization": f"Bearer {os.getenv('API_TOKEN', '')}"},
            )
            response.raise_for_status()
    except httpx.HTTPError:
        logger.warning("Could not delete temporary executor thread %s", thread_id, exc_info=True)


def _run_key(user_id: str, thread_id: str) -> PlannerRun | None:
    with session_scope(get_default_session_factory()) as session:
        return session.scalar(select(PlannerRun).where(
            PlannerRun.user_id == user_id, PlannerRun.thread_id == thread_id
        ))


def _save_run(user_id: str, thread_id: str, state: dict[str, Any] | None) -> None:
    with session_scope(get_default_session_factory()) as session:
        row = session.scalar(select(PlannerRun).where(
            PlannerRun.user_id == user_id, PlannerRun.thread_id == thread_id
        ))
        if state is None:
            if row:
                session.delete(row)
        elif row:
            row.state = state
            row.updated_at = datetime.now(timezone.utc)
        else:
            session.add(PlannerRun(user_id=user_id, thread_id=thread_id, state=state))


async def run_planner(user_id: str, thread_id: str, text: str) -> dict[str, Any]:
    """Plan, execute subtasks through Agent API, observe, and re-plan."""
    logger.info("Memento request started user=%s thread=%s chars=%d", user_id, thread_id, len(text))
    saved_run = _run_key(user_id, thread_id)
    saved_state = saved_run.state if saved_run else {}
    if saved_state.get("pending"):
        raise RuntimeError("This planner thread is awaiting an executor decision")
    conversation = list(saved_state.get("conversation", []))[-12:]
    pending_memories = list(saved_state.get("pending_memories", []))
    conversation_with_request = conversation + [{"role": "user", "content": text}]
    mark_user_corrections(user_id, thread_id, text)
    touch_pending_cases(user_id, thread_id)
    cases = retrieve_cases(user_id, text)
    logger.info("Memento retrieved %d labeled cases user=%s", len(cases), user_id)
    history: list[dict[str, Any]] = []
    complete_plan: list[dict[str, Any]] = []
    all_tools: list[dict[str, Any]] = []
    plan_id = uuid4().hex[:12]
    used_tokens = 0
    executor_tokens = 0
    trace_urls: list[str] = []

    for cycle in range(3):
        logger.info("Memento planning cycle started user=%s thread=%s cycle=%d", user_id, thread_id, cycle + 1)
        prompt = {
            "request": text,
            "recent_conversation": conversation,
            "similar_cases": cases,
            "executor_results": history,
            "cycle": cycle + 1,
        }
        response, planner_traces = await _invoke_planner([
            SystemMessage(content=PLANNER_SYSTEM),
            HumanMessage(content=json.dumps(prompt, ensure_ascii=False)),
        ], user_id, thread_id, purpose=f"planning-cycle-{cycle + 1}")
        trace_urls.extend(planner_traces)
        usage = getattr(response, "usage_metadata", None) or {}
        used_tokens += int(usage.get("total_tokens", 0) or 0)
        try:
            data = _parse_json(response.content)
        except ValueError:
            output_text = _content_text(response.content)
            logger.warning(
                "Memento planner returned malformed JSON; retrying format repair "
                "user=%s thread=%s cycle=%d output_chars=%d",
                user_id, thread_id, cycle + 1, len(output_text),
            )
            if os.getenv("LOG_REQUEST_CONTENT", "false").lower() in {"1", "true", "yes", "on"}:
                logger.info(
                    "Memento malformed planner output user=%s thread=%s output=%r",
                    user_id, thread_id, output_text[:2000],
                )

            repaired = None
            try:
                repaired, repair_traces = await _invoke_planner(
                    _repair_messages(text, response.content, cases, history), user_id, thread_id,
                    purpose="json-format-retry",
                )
                trace_urls.extend(repair_traces)
                repair_usage = getattr(repaired, "usage_metadata", None) or {}
                used_tokens += int(repair_usage.get("total_tokens", 0) or 0)
                data = _parse_json(repaired.content)
                logger.info("Memento planner JSON repair succeeded user=%s thread=%s cycle=%d", user_id, thread_id, cycle + 1)
            except Exception:
                logger.exception(
                    "Memento planner JSON repair failed user=%s thread=%s cycle=%d",
                    user_id, thread_id, cycle + 1,
                )
                if complete_plan:
                    completed = "; ".join(
                        " ".join(str(item.get("result", "")).split())[:240]
                        for item in history if item.get("result")
                    )
                    data = {
                        "final_answer": (
                            "Планировщик не смог сформировать следующий шаг. "
                            f"Результаты уже выполненных шагов: {completed or 'нет подтверждённых результатов'}. "
                            "Новые действия не запускал, чтобы избежать повтора."
                        )
                    }
                else:
                    fallback = (
                        "Безопасно выполни исходную просьбу напрямую доступными инструментами. "
                        "Сначала проверь текущее расписание и конфликты; не выдумывай данные и не повторяй "
                        "необратимые действия без нужного подтверждения. Исходная просьба: "
                        f"{text}"
                    )
                    if cases:
                        fallback += (
                            "\nИспользуй эти похожие случаи Memento как подсказки, адаптируя их к текущему "
                            "расписанию. Учитывай reward=0 как предупреждение об ошибке, не копируй такое действие: "
                            + json.dumps(cases[:3], ensure_ascii=False)
                        )
                    data = {"plan": [{"id": 1, "description": fallback}]}
                    logger.warning(
                        "Memento delegating original request directly after JSON repair failure "
                        "user=%s thread=%s cycle=%d",
                        user_id, thread_id, cycle + 1,
                    )
        final = data.get("final_answer")
        if final:
            user_text = str(final)
            memory_outcome = user_text
            if history:
                memory_response, final_traces = await _invoke_planner([
                    SystemMessage(content=PLANNER_FINAL_PROMPT),
                    HumanMessage(content=json.dumps({
                        "request": text, "plan": complete_plan, "results": history,
                        "tool_results": all_tools,
                    }, ensure_ascii=False)),
                ], user_id, thread_id, purpose="final-response")
                trace_urls.extend(final_traces)
                final_usage = getattr(memory_response, "usage_metadata", None) or {}
                used_tokens += int(final_usage.get("total_tokens", 0) or 0)
                memory_outcome = str(memory_response.content or user_text)
                user_text = str(history[-1].get("result") or user_text)
            memory = _memory_draft(
                user_id, thread_id, text, complete_plan, memory_outcome, all_tools
            )
            pending_memories.append(memory)
            _save_run(user_id, thread_id, {
                "pending": False,
                "conversation": (conversation_with_request + [{"role": "assistant", "content": user_text}])[-12:],
                "pending_memories": pending_memories[-20:],
            })
            return {
                "text": user_text, "interrupts": [], "trace_url": None,
                "planner_tokens": used_tokens, "executor_tokens": executor_tokens,
                "trace_urls": trace_urls, "tools": all_tools, "memory_id": memory["id"],
            }
        tasks = data.get("plan")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Planner returned an empty plan")
        logger.info("Memento planner produced %d candidate subtasks cycle=%d", len(tasks), cycle + 1)
        new_tasks = []
        completed_signatures = {
            " ".join(item["description"].casefold().split()).rstrip(" .!?;:")
            for item in complete_plan
        }
        for task in tasks:
            description = str(task.get("description", "")).strip()
            if not description:
                continue
            signature = " ".join(description.casefold().split()).rstrip(" .!?;:")
            if signature in completed_signatures:
                continue
            normalized = {"id": len(complete_plan) + 1, "description": description}
            complete_plan.append(normalized)
            completed_signatures.add(signature)
            new_tasks.append(normalized)
        if len(complete_plan) > 8:
            raise ValueError("Planner exceeded the 8-subtask limit")
        cycle_tool_start = len(all_tools)
        for task in new_tasks:
            description = task["description"]
            logger.info("Memento dispatching subtask id=%s description=%s", task["id"], description)
            executor_thread = f"m-{plan_id}-{task['id']}"
            executor_text = (
                "Краткий контекст предыдущих сообщений:\n"
                f"{json.dumps(conversation, ensure_ascii=False)}\n\n"
                f"Исходная просьба пользователя:\n{text}\n\n"
                f"Твоя подзадача как исполнителя:\n{description}\n\n"
                "Выполни эту подзадачу доступными инструментами. Учитывай исходную просьбу, "
                "а при необходимости уточни факты через инструменты. Не отправляй промежуточные обещания; "
                "после выполнения дай короткий фактический результат без пересказа процесса."
            )
            result = await _agent_request(
                "chat", executor_thread, {"user_id": user_id, "text": executor_text}
            )
            all_tools.extend(result["tools"])
            executor_tokens += result.get("executor_tokens", 0)
            trace_urls.extend(result.get("trace_urls", []))
            history.append({"task": description, "result": result["text"]})
            if result["interrupts"]:
                state = {
                    "pending": True,
                    "conversation": conversation_with_request,
                    "pending_memories": pending_memories,
                    "request": text, "plan_id": plan_id, "plan": complete_plan,
                    "history": history, "tools": all_tools, "planner_tokens": used_tokens,
                    "executor_tokens": executor_tokens, "trace_urls": trace_urls,
                    "executor_thread": executor_thread,
                    "interrupt_id": result["interrupts"][0].get("id"),
                    "task_index": complete_plan.index(task),
                }
                _save_run(user_id, thread_id, state)
                result["planner_tokens"] = used_tokens
                result["executor_tokens"] = executor_tokens
                result["trace_urls"] = trace_urls
                return result
            await _delete_agent_thread(user_id, executor_thread)
        # A successful executor run is enough to finish planning. Replanning is
        # reserved for failed tool actions; final-response below writes a textual
        # precedent for Memento. The executor's own answer goes back to the user.
        if not any(item.get("status") == "error" for item in all_tools[cycle_tool_start:]):
            break

    memory_response, planner_traces = await _invoke_planner([
        SystemMessage(content=PLANNER_FINAL_PROMPT),
        HumanMessage(content=json.dumps({
            "request": text, "plan": complete_plan, "results": history,
            "tool_results": all_tools,
        }, ensure_ascii=False)),
    ], user_id, thread_id, purpose="final-response")
    trace_urls.extend(planner_traces)
    final_usage = getattr(memory_response, "usage_metadata", None) or {}
    used_tokens += int(final_usage.get("total_tokens", 0) or 0)
    user_text = str(history[-1].get("result") or "") if history else ""
    memory_outcome = str(memory_response.content or user_text)
    user_text = user_text or memory_outcome
    memory = _memory_draft(
        user_id, thread_id, text, complete_plan, memory_outcome, all_tools
    )
    pending_memories.append(memory)
    logger.info(
        "Memento request completed user=%s thread=%s planner_tokens=%d executor_tokens=%d",
        user_id, thread_id, used_tokens, executor_tokens,
    )
    _save_run(user_id, thread_id, {
        "pending": False,
        "conversation": (conversation_with_request + [{"role": "assistant", "content": user_text}])[-12:],
        "pending_memories": pending_memories[-20:],
    })
    return {
        "text": user_text, "interrupts": [],
        "trace_url": None, "planner_tokens": used_tokens,
        "executor_tokens": executor_tokens, "trace_urls": trace_urls, "tools": all_tools,
        "memory_id": memory["id"],
    }


async def resume_planner(user_id: str, thread_id: str, interrupt_id: str, decision: dict[str, Any]) -> dict[str, Any]:
    row = _run_key(user_id, thread_id)
    if row is None:
        raise ValueError("No paused planner run exists for this conversation")
    state = row.state
    if not state.get("pending") or state.get("interrupt_id") != interrupt_id:
        raise ValueError("Approval is stale; fetch planner state again")
    resumed = await _agent_request(
        "resume", state["executor_thread"],
        {"user_id": user_id, "interrupt_id": interrupt_id, "decision": decision},
    )
    state["history"].append({
        "task": state["plan"][state["task_index"]]["description"],
        "result": resumed["text"],
    })
    state["tools"].extend(resumed["tools"])
    state["executor_tokens"] += resumed.get("executor_tokens", 0)
    state["trace_urls"].extend(resumed.get("trace_urls", []))
    if resumed["interrupts"]:
        state["interrupt_id"] = resumed["interrupts"][0].get("id")
        _save_run(user_id, thread_id, state)
        resumed["planner_tokens"] = state["planner_tokens"]
        resumed["executor_tokens"] = state["executor_tokens"]
        resumed["trace_urls"] = state["trace_urls"]
        resumed["tools"] = state["tools"]
        return resumed
    await _delete_agent_thread(user_id, state["executor_thread"])

    if decision.get("type") == "reject":
        state["task_index"] = len(state["plan"])

    for task in state["plan"][state["task_index"] + 1:]:
        executor_thread = f"{state['executor_thread']}-{task['id']}"
        executor_text = (
            "Краткий контекст предыдущих сообщений:\n"
            f"{json.dumps(state.get('conversation', []), ensure_ascii=False)}\n\n"
            f"Исходная просьба пользователя:\n{state['request']}\n\n"
            f"Твоя подзадача как исполнителя:\n{task['description']}\n\n"
            "Выполни подзадачу инструментами. Не описывай процесс. Верни только короткий фактический результат."
        )
        result = await _agent_request(
            "chat", executor_thread, {"user_id": user_id, "text": executor_text}
        )
        state["tools"].extend(result["tools"])
        state["executor_tokens"] += result.get("executor_tokens", 0)
        state["trace_urls"].extend(result.get("trace_urls", []))
        state["history"].append({"task": task["description"], "result": result["text"]})
        if result["interrupts"]:
            state["executor_thread"] = executor_thread
            state["interrupt_id"] = result["interrupts"][0].get("id")
            state["task_index"] = task["id"] - 1
            _save_run(user_id, thread_id, state)
            result["planner_tokens"] = state["planner_tokens"]
            result["executor_tokens"] = state["executor_tokens"]
            result["trace_urls"] = state["trace_urls"]
            result["tools"] = state["tools"]
            return result
        await _delete_agent_thread(user_id, executor_thread)

    memory_response, planner_traces = await _invoke_planner([
        SystemMessage(content=PLANNER_FINAL_PROMPT),
        HumanMessage(content=json.dumps({
            "request": state["request"], "plan": state["plan"],
            "results": state["history"], "tool_results": state["tools"],
        }, ensure_ascii=False)),
    ], user_id, thread_id, purpose="final-response")
    summary_usage = getattr(memory_response, "usage_metadata", None) or {}
    planner_tokens = state["planner_tokens"] + int(summary_usage.get("total_tokens", 0) or 0)
    user_text = str(state["history"][-1].get("result") or "") if state["history"] else ""
    memory_outcome = str(memory_response.content or user_text)
    user_text = user_text or memory_outcome
    memory = _memory_draft(
        user_id, thread_id, state["request"], state["plan"],
        memory_outcome, state["tools"],
    )
    conversation = list(state.get("conversation", []))
    conversation.append({"role": "assistant", "content": user_text})
    pending_memories = list(state.get("pending_memories", []))
    pending_memories.append(memory)
    _save_run(user_id, thread_id, {
        "pending": False, "conversation": conversation[-12:],
        "pending_memories": pending_memories[-20:],
    })
    return {
        "text": user_text, "interrupts": [], "trace_url": None,
        "planner_tokens": planner_tokens,
        "executor_tokens": state["executor_tokens"],
        "trace_urls": state["trace_urls"] + planner_traces, "tools": state["tools"],
        "memory_id": memory["id"],
    }


def _memory_draft(user_id, thread_id, text, plan, outcome, tools) -> dict[str, Any]:
    write_tools = {
        "calendar_add_event", "calendar_delete_event", "calendar_update_event_details",
        "calendar_reschedule_event", "task_create", "task_complete", "task_update", "task_delete",
    }
    mutations = [item for item in tools if item.get("name") in write_tools]
    failed = any(item.get("status") == "error" for item in mutations)
    rejected = any(
        "отменено пользователем" in str(item.get("result", "")).lower()
        or "запросил изменение" in str(item.get("result", "")).lower()
        for item in mutations
    )
    if failed or rejected:
        reward, evidence = 0, "executor_rejected_or_failed"
    elif mutations:
        reward, evidence = None, "pending_success"
    else:
        reward, evidence = None, "user_saved"
    return {
        "id": uuid4().hex[:16], "thread_id": thread_id, "task_text": text, "plan": plan,
        "outcome": str(outcome),
        "reward": reward, "evidence": evidence,
    }


def resolve_memory_choice(user_id: str, memory_id: str, save: bool) -> bool:
    """Persist a completed interaction only after the user explicitly opts in."""
    draft = None
    with session_scope(get_default_session_factory()) as session:
        rows = session.scalars(select(PlannerRun).where(PlannerRun.user_id == user_id)).all()
        for row in rows:
            pending = (row.state or {}).get("pending_memories", [])
            match = next((item for item in pending if item.get("id") == memory_id), None)
            if match:
                draft = dict(match)
                break
    if draft is None:
        return False
    vector = None
    if save:
        try:
            vector = _embeddings().embed_query(draft["task_text"])
        except Exception:
            logger.exception("Could not embed user-approved Memento case; saving without vector")
        now = datetime.now(timezone.utc)
    # Remove the one-time choice and insert the case in the same transaction.
    with session_scope(get_default_session_factory()) as session:
        rows = session.scalars(select(PlannerRun).where(PlannerRun.user_id == user_id)).all()
        selected = None
        for row in rows:
            state = dict(row.state or {})
            pending = list(state.get("pending_memories", []))
            if any(item.get("id") == memory_id for item in pending):
                state["pending_memories"] = [item for item in pending if item.get("id") != memory_id]
                row.state = state
                selected = True
                break
        if not selected:
            return False
        if save:
            session.add(PlannerCase(
                user_id=user_id, thread_id=draft["thread_id"], task_text=draft["task_text"],
                plan=draft["plan"], outcome=draft["outcome"], reward=draft["reward"],
                evidence=draft["evidence"], embedding=vector,
                created_at=now, last_activity=now,
            ))
    if save:
        logger.info("Memento case saved by user choice user=%s memory_id=%s reward=%s", user_id, memory_id, draft["reward"])
    else:
        logger.info("Memento case declined by user user=%s memory_id=%s", user_id, memory_id)
    return True
