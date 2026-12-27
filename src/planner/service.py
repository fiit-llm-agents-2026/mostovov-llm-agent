import asyncio
import json
import logging
import os
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.model_config import chat_model
from src.observability.costs import calculate_messages_cost_rub, load_token_rates
from src.planner.executor import agent_request, delete_agent_thread
from src.planner.repository import (
    _embeddings,
    close_idle_cases,
    apply_memory_choice as _finish_memory_choice,
    find_pending_memory as _find_pending_memory,
    get_planner_run as _run_key,
    mark_user_corrections,
    get_similar_cases,
    save_planner_run as _save_run,
    touch_pending_cases,
)

logger = logging.getLogger("app.planner")

PLANNER_SYSTEM = """Ты — мета-планировщик личного календарного агента. Составляй компактный план из конкретных подзадач для существующего агента-исполнителя. Обычно достаточно одной подзадачи; не возвращай больше трёх.
Учитывай похожие успешные и неуспешные случаи, но проверяй их применимость к текущему расписанию. У случая без reward нет оценки успешности: пользователь сохранил его как контекст, но это не означает, что план был успешным. Не выдумывай факты о календаре: исполнитель проверит их инструментами. Не пересказывай запрос пользователя в описании подзадачи. Не создавай подзадачи ради разбивки.
Запросы о личном расписании, задачах и изменениях всегда передавай исполнителю как подзадачи; не отвечай на них напрямую. Финальный ответ без вызова исполнителя допустим только для приветствия или другого простого сообщения без данных пользователя.
После получения результата исполнителя не повторяй выполненный поиск или действие. Добавляй подзадачу повторно только если результат прямо показывает, что необходимое действие не выполнено и требуется конкретный следующий шаг. Не разбивай задачу на повторные формулировки одного действия.
Ответ всегда должен быть одним JSON-объектом без Markdown: либо {"plan":[{"id":1,"description":"..."}]}, либо {"final_answer":"..."}. После результата исполнителя финальный ответ должен содержать только итог и важные детали, обычно 1–3 коротких предложения. Не перечисляй лишние находки и не предлагай дополнительные услуги."""
PLANNER_FINAL_PROMPT = """Ты формируешь outcome-прецедент для долговременной памяти, а не ответ пользователю.
Ответь кратко: обычно 1–2 коротких предложения. Укажи план того, как выполнялась задача: какие инструменты и в какой последовательности вызывались, какие результаты они получили и как эти результаты повлияли на решение. Можешь указать основные тонкие места или неудачные попытки.
Не пересказывай каждый шаг поиска; опиши полезный для будущего планировщика прецедент. Не перечисляй похожие записи и не предлагай дополнительную помощь. Используй только данные из запроса, плана, результатов исполнителя и инструментов. Верни обычный связный текст, не JSON."""

def _parse_json(content: Any) -> dict[str, Any]:
    """Разбирает ответ модели и проверяет, что в нём есть план или финальный ответ."""
    text = _content_text(content).strip()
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
    """Преобразует текстовый ответ модели или его список блоков в строку."""
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return str(content or "")


def _repair_messages(request: str, invalid_output: Any, cases: list[dict[str, Any]], history: list[dict[str, str]]):
    """Формирует сообщения для повторного запроса с исправлением формата ответа."""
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
    """Вызывает модель planner и возвращает ответ вместе со ссылками на traces."""
    model_name = os.getenv("MODEL_CHEAP", "<missing MODEL_CHEAP>")
    provider = os.getenv("LLM_PROVIDER", "openai_compat")
    base_url = "Google GenAI" if provider == "google_genai" else os.getenv("LLM_BASE_URL", "Google GenAI")
    logger.info(
        "Memento meta-planner model call started purpose=%s user=%s thread=%s provider=%s model=%s endpoint=%s",
        purpose, user_id, thread_id, provider, model_name, base_url,
    )
    config: dict[str, Any] = {
        "run_name": f"memento/{purpose}",
        "metadata": {
            "langfuse_session_id": f"{user_id}:{thread_id}",
            "langfuse_user_id": user_id,
            "langfuse_tags": [
                "memento", "planner", purpose,
                *(["eval"] if user_id.startswith("scenario-") else []),
            ],
        },
    }
    handler = None
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        config["callbacks"] = [handler]
    try:
        response = await chat_model("cheap", max_tokens=1200).ainvoke(messages, config=config)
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

        client = get_client()
        try:
            cost_rub = calculate_messages_cost_rub([response], load_token_rates())
            if cost_rub is not None:
                client.create_score(
                    name="provider_cost_rub",
                    value=cost_rub,
                    trace_id=trace_id,
                    data_type="NUMERIC",
                    comment="DeepSeek estimate from configured RUB per-million-token rates",
                    metadata={"currency": "RUB", "provider": "DeepSeek"},
                )
        except Exception:
            logger.exception("Could not attach planner provider cost to Langfuse trace=%s", trace_id)
        trace_urls.append(client.get_trace_url(trace_id=trace_id))
    return response, trace_urls


async def _dispatch_executor_task(
    user_id: str,
    executor_thread: str,
    conversation: list[dict[str, str]],
    request: str,
    description: str,
) -> dict[str, Any]:
    """Передаёт подзадачу executor и возвращает собранные события его ответа."""
    executor_text = (
        "Краткий контекст предыдущих сообщений:\n"
        f"{json.dumps(conversation, ensure_ascii=False)}\n\n"
        f"Исходная просьба пользователя:\n{request}\n\n"
        f"Твоя подзадача как исполнителя:\n{description}\n\n"
        "Выполни эту подзадачу доступными инструментами. Учитывай исходную просьбу, "
        "а при необходимости уточни факты через инструменты. Не отправляй промежуточные обещания; "
        "после выполнения дай короткий фактический результат без пересказа процесса."
    )
    return await agent_request(
        "chat", executor_thread, {"user_id": user_id, "text": executor_text}
    )


def _track_executor_result(
    history: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    trace_urls: list[str],
    description: str,
    result: dict[str, Any],
) -> int:
    """Добавляет результат executor в историю и возвращает число его токенов."""
    history.append({"task": description, "result": result["text"]})
    tools.extend(result["tools"])
    trace_urls.extend(result.get("trace_urls", []))
    return int(result.get("executor_tokens", 0) or 0)


def _with_execution_metadata(
    result: dict[str, Any],
    planner_tokens: int,
    executor_tokens: int,
    trace_urls: list[str],
    retrieved_cases: int,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Добавляет к ответу executor общие счётчики и метаданные planner."""
    result.update(
        planner_tokens=planner_tokens,
        executor_tokens=executor_tokens,
        trace_urls=trace_urls,
        retrieved_cases=retrieved_cases,
    )
    if tools is not None:
        result["tools"] = tools
    return result


def _finalize_run(user_id: str, thread_id: str, request: str, plan: list[dict[str, Any]],
    outcome: str, history: list[dict[str, Any]], tools: list[dict[str, Any]],
    planner_tokens: int, executor_tokens: int,
    trace_urls: list[str], retrieved_cases: int,
    conversation: list[dict[str, str]], pending_memories: list[dict[str, Any]],
) -> dict[str, Any]:
    """Сохраняет завершённый ход и собирает стандартный ответ planner."""
    memory = _memory_draft(user_id, thread_id, request, plan, outcome, history, tools)
    pending_memories = (pending_memories + [memory])[-20:]
    conversation = (conversation + [{"role": "assistant", "content": outcome}])[-12:]
    _save_run(user_id, thread_id, {
        "pending": False,
        "conversation": conversation,
        "pending_memories": pending_memories,
    })
    logger.info(
        "Memento request completed user=%s thread=%s planner_tokens=%d executor_tokens=%d",
        user_id, thread_id, planner_tokens, executor_tokens,
    )
    return {
        "text": outcome,
        "interrupts": [],
        "trace_url": None,
        "planner_tokens": planner_tokens,
        "executor_tokens": executor_tokens,
        "trace_urls": trace_urls,
        "tools": tools,
        "memory_id": memory["id"],
        "retrieved_cases": retrieved_cases,
    }


async def run_planner(user_id: str, thread_id: str, text: str) -> dict[str, Any]:
    """Строит план, выполняет его через executor и сохраняет итог хода."""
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
    cases = get_similar_cases(user_id, text)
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
            if history:
                user_text = str(history[-1].get("result") or user_text)
            return _finalize_run(
                user_id, thread_id, text, complete_plan, user_text, history, all_tools,
                used_tokens, executor_tokens, trace_urls, len(cases),
                conversation_with_request, pending_memories,
            )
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
            result = await _dispatch_executor_task(
                user_id, executor_thread, conversation, text, description
            )
            executor_tokens += _track_executor_result(
                history, all_tools, trace_urls, description, result
            )
            if result["interrupts"]:
                state = {
                    "pending": True,
                    "conversation": conversation_with_request,
                    "pending_memories": pending_memories,
                    "request": text, "plan_id": plan_id, "plan": complete_plan,
                    "history": history, "tools": all_tools, "planner_tokens": used_tokens,
                    "executor_tokens": executor_tokens, "trace_urls": trace_urls,
                    "retrieved_cases": len(cases),
                    "executor_thread": executor_thread,
                    "interrupt_id": result["interrupts"][0].get("id"),
                    "task_index": complete_plan.index(task),
                }
                _save_run(user_id, thread_id, state)
                return _with_execution_metadata(result, used_tokens, executor_tokens, trace_urls, len(cases))
            await delete_agent_thread(user_id, executor_thread)
        # A successful executor run is enough to finish planning. Replanning is
        # reserved for failed tool actions.
        if not any(item.get("status") == "error" for item in all_tools[cycle_tool_start:]):
            break

    user_text = str(history[-1].get("result") or "") if history else ""
    return _finalize_run(
        user_id, thread_id, text, complete_plan, user_text, history, all_tools,
        used_tokens, executor_tokens, trace_urls, len(cases),
        conversation_with_request, pending_memories,
    )


async def resume_planner(user_id: str, thread_id: str, interrupt_id: str, decision: dict[str, Any]) -> dict[str, Any]:
    """Продолжает приостановленный ход planner после решения пользователя."""
    row = _run_key(user_id, thread_id)
    if row is None:
        raise ValueError("No paused planner run exists for this conversation")
    state = row.state
    if not state.get("pending") or state.get("interrupt_id") != interrupt_id:
        raise ValueError("Approval is stale; fetch planner state again")
    resumed = await agent_request(
        "resume", state["executor_thread"],
        {"user_id": user_id, "interrupt_id": interrupt_id, "decision": decision},
    )
    state["executor_tokens"] += _track_executor_result(
        state["history"],
        state["tools"],
        state["trace_urls"],
        state["plan"][state["task_index"]]["description"],
        resumed,
    )
    if resumed["interrupts"]:
        state["interrupt_id"] = resumed["interrupts"][0].get("id")
        _save_run(user_id, thread_id, state)
        return _with_execution_metadata(resumed, state["planner_tokens"], state["executor_tokens"],
            state["trace_urls"], state.get("retrieved_cases", 0), state["tools"])
    await delete_agent_thread(user_id, state["executor_thread"])

    if decision.get("type") == "reject":
        state["task_index"] = len(state["plan"])

    for task in state["plan"][state["task_index"] + 1:]:
        executor_thread = f"{state['executor_thread']}-{task['id']}"
        result = await _dispatch_executor_task(
            user_id,
            executor_thread,
            state.get("conversation", []),
            state["request"],
            task["description"],
        )
        state["executor_tokens"] += _track_executor_result(
            state["history"],
            state["tools"],
            state["trace_urls"],
            task["description"],
            result,
        )
        if result["interrupts"]:
            state["executor_thread"] = executor_thread
            state["interrupt_id"] = result["interrupts"][0].get("id")
            state["task_index"] = task["id"] - 1
            _save_run(user_id, thread_id, state)
            return _with_execution_metadata(
                result,
                state["planner_tokens"],
                state["executor_tokens"],
                state["trace_urls"],
                state.get("retrieved_cases", 0),
                state["tools"],
            )
        await delete_agent_thread(user_id, executor_thread)

    user_text = str(state["history"][-1].get("result") or "") if state["history"] else ""
    return _finalize_run(
        user_id,
        thread_id,
        state["request"],
        state["plan"],
        user_text,
        state["history"],
        state["tools"],
        state["planner_tokens"],
        state["executor_tokens"],
        state["trace_urls"],
        state.get("retrieved_cases", 0),
        list(state.get("conversation", [])),
        list(state.get("pending_memories", [])),
    )


def _memory_draft(user_id, thread_id, text, plan, outcome, results, tools) -> dict[str, Any]:
    """Создаёт черновик кейса и предварительно оценивает результат executor."""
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
        "outcome": str(outcome), "results": results, "tool_results": tools,
        "reward": reward, "evidence": evidence,
    }


async def resolve_memory_choice(user_id: str, memory_id: str, save: bool) -> bool:
    """Сохраняет или отклоняет черновик памяти после выбора пользователя."""
    draft = await asyncio.to_thread(_find_pending_memory, user_id, memory_id)
    if draft is None:
        return False

    vector = None
    if save:
        if draft.get("results") or draft.get("tool_results"):
            try:
                response, _ = await _invoke_planner([
                    SystemMessage(content=PLANNER_FINAL_PROMPT),
                    HumanMessage(content=json.dumps({
                        "request": draft["task_text"],
                        "plan": draft["plan"],
                        "results": draft.get("results", []),
                        "tool_results": draft.get("tool_results", []),
                    }, ensure_ascii=False)),
                ], user_id, draft["thread_id"], purpose="memory-outcome")
                draft["outcome"] = str(response.content or draft["outcome"]).strip()
            except Exception:
                logger.exception("Could not summarize user-approved Memento case; using executor answer")
        try:
            vector = await asyncio.to_thread(lambda: next(_embeddings().embed([draft["task_text"]])).tolist())
        except Exception:
            logger.exception("Could not embed user-approved Memento case; saving without vector")

    return await asyncio.to_thread(
        _finish_memory_choice, user_id, memory_id, save, draft, vector
    )
