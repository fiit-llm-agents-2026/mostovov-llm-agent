import matplotlib.pyplot as plt
import json
import os
import time
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langfuse import get_client
from langgraph.types import Command

from src.database.migrations import upgrade_database
from src.observability.costs import calculate_messages_cost_rub, load_token_rates

load_dotenv()

import httpx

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
    """Return a small create, inspect, and confirmed-delete demo conversation."""
    demo_id = uuid4().hex[:8]
    thread_id = f"delete-confirmation-demo-{demo_id}"
    title = f"Демо удаления HITL {demo_id} старое"
    return [
        {
            "user_id": "local-demo-user2",
            "thread_id": thread_id,
            "text": f"Создай задачу на завтра в 12:00 с названием '{title}', описанием 'Проверка подтверждения удаления'.",
        },
        {
            "user_id": "local-demo-user2",
            "thread_id": thread_id,
            "text": f"Найди задачу '{title}' и покажи её подробности.",
        },
        {
            "user_id": "local-demo-user2",
            "thread_id": thread_id,
            "text": f"Удали задачу '{title}'",
        },
    ]
    # return [
    #     {
    #         "user_id": "local-demo-user2",
    #         "thread_id": thread_id,
    #         "text": f"Создай задачу с названием '{title}', описанием 'Проверка подтверждения удаления' и без дедлайна.",
    #     },
    #     {
    #         "user_id": "local-demo-user2",
    #         "thread_id": thread_id,
    #         "text": f"Найди задачу '{title}' и покажи её подробности.",
    #     },
    #     {
    #         "user_id": "local-demo-user2",
    #         "thread_id": thread_id,
    #         "text": f"Удали задачу '{title}'. Перед удалением обязательно запроси подтверждение.",
    #     },
    # ]


def run_streaming_turn(app, user_text: str, config: dict):
    value = {"messages": [HumanMessage(content=user_text)]}
    turn_ai_messages = []
    seen_message_ids = set()
    while True:
        paused_for_confirmation = False
        for mode, event in app.stream(
            value,
            config=config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                chunk, _metadata = event
                if isinstance(chunk, AIMessageChunk) and chunk.text:
                    print(chunk.text, end="", flush=True)
            elif "__interrupt__" in event:
                pause = event["__interrupt__"][0].value
                print("\n\nТребуется подтверждение действия:")
                print(json.dumps(pause, ensure_ascii=False, indent=2))
                answer = input("Подтвердить удаление? [y/N] или [e] для внесения комментария: ").strip().lower()

                if answer in {"e", "е", "edit"}:
                    decision = "edit"
                    comment = input("Введи комментарий для модели: ").strip()
                    resume_payload = {"type": "edit", "comment": comment}
                    print(f"Решение: запрос на изменение с комментарием: '{comment}'\n")
                elif answer in {"y", "yes", "д", "да"}:
                    decision = "approve"
                    resume_payload = {"type": "approve"}
                    print("Решение: подтверждено\n")
                else:
                    decision = "reject"
                    resume_payload = {"type": "reject"}
                    print("Решение: отклонено\n")
                value = Command(resume=resume_payload)
                paused_for_confirmation = True
                print(f"Решение: {'подтверждено' if decision == 'approve' else 'отклонено'}\n")
            else:
                for delta in event.values():
                    for message in (delta or {}).get("messages", []):
                        if isinstance(message, AIMessage) and message.id not in seen_message_ids:
                            seen_message_ids.add(message.id)
                            turn_ai_messages.append(message)
                        if isinstance(message, AIMessage) and message.tool_calls:
                            for call in message.tool_calls:
                                args = json.dumps(call.get("args", {}), ensure_ascii=False)
                                print(f"\n[Вызов инструмента {call['name']}: {args}]")
                        elif isinstance(message, ToolMessage):
                            print(f"\n[Результат {message.name}]: {message.content}")
        if not paused_for_confirmation:
            break
    print()
    return app.get_state(config).values, turn_ai_messages


def run_memento_turn(user_text: str, user_id: str, thread_id: str):
    """Run one terminal turn through the optional Docker planner service."""
    base_url = os.getenv("MEMENTO_API_URL", "http://localhost:8109").rstrip("/")
    token = os.getenv("API_TOKEN", "")
    if len(token) < 24:
        raise RuntimeError("Set API_TOKEN to connect main.py to the planner service")
    request = {"user_id": user_id, "text": user_text}
    path = f"{base_url}/chat/{thread_id}"
    result_text = ""
    trace_urls: list[str] = []
    planner_tokens = executor_tokens = 0
    print(f"[Memento] Отправляю запрос в Planner API: {base_url}")
    while True:
        with httpx.Client(timeout=3600, trust_env=False) as client:
            with client.stream(
                "POST", path, json=request,
                headers={"Authorization": f"Bearer {token}"},
            ) as response:
                response.raise_for_status()
                print(f"[Memento] Planner API ответил HTTP {response.status_code}")
                events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
        interrupt = None
        for event in events:
            if event["type"] == "text":
                result_text += event.get("text", "")
            elif event["type"] == "interrupt":
                interrupt = event
            elif event["type"] == "planner_usage":
                planner_tokens = max(planner_tokens, int(event.get("total_tokens", 0) or 0))
                executor_tokens = max(executor_tokens, int(event.get("executor_tokens", 0) or 0))
                print(
                    f"[Memento] Токены: планировщик={planner_tokens}, "
                    f"исполнитель={executor_tokens}"
                )
            elif event["type"] == "trace":
                if event.get("url"):
                    trace_urls.append(event["url"])
            elif event["type"] == "error":
                raise RuntimeError(event.get("message", "Planner request failed"))
        if interrupt is None:
            break
        print("\n\nТребуется подтверждение действия:")
        print(json.dumps(interrupt.get("value", {}), ensure_ascii=False, indent=2))
        answer = input("Подтвердить? [y/N] или [e] для изменения: ").strip().lower()
        if answer in {"e", "е", "edit"}:
            decision = {"type": "edit", "comment": input("Комментарий: ").strip()}
        elif answer in {"y", "yes", "д", "да"}:
            decision = {"type": "approve"}
        else:
            decision = {"type": "reject"}
        path = f"{base_url}/resume/{thread_id}"
        request = {
            "user_id": user_id,
            "interrupt_id": interrupt["id"],
            "decision": decision,
        }
    print(result_text)
    print(f"Планировщик: {planner_tokens} токенов; исполнитель: {executor_tokens} токенов")
    for trace_url in trace_urls:
        print(f"Langfuse trace: {trace_url}")
    response = AIMessage(content=result_text)
    return {"messages": [response]}, [response]

if __name__ == "__main__":
    memento_enabled = os.getenv("MEMENTO_ENABLED", "false").lower() in {"1", "true", "yes", "on"}
    print("--start update db--")
    #upgrade_database()
    print("--update end--")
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

    handler = None
    if not memento_enabled:
        try:
            from langfuse.langchain import CallbackHandler

            handler = CallbackHandler()
            config["callbacks"] = [handler]
            print("Langfuse активирован\n")
        except Exception as e:
            print(f"Не удалось подключить Langfuse: {e}")

    client = get_client()
    token_rates = load_token_rates()
    lesson_run_id = uuid4().hex[:10]
    print(f"Langfuse experiment: session-07-main-{lesson_run_id}")
    # run_chat("Меня зовут Дима, я учусь в университете.", "thread-1", config)
    # run_chat("Привет! Как меня зовут?", "thread-2", config)
    # run_chat("Скажи что у меня будет в 2026-10-08?", "thread-1", config)
    history_full = []
    history_sum = []

    if memento_enabled:
        full_app = sum_app = None
    else:
        from src.agent.runtime import close_runtime, create_graph
        full_app = create_graph(use_summary=False)
        sum_app = create_graph(use_summary=True)

    trace_ids_full = []
    trace_ids_sum = []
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
        config["run_name"] = "main/delete-confirmation-demo"
        config["metadata"] = {
            "langfuse_session_id": thread_id,
            "langfuse_user_id": user_id,
            "langfuse_tags": ["session-07", "main", lesson_run_id, "summary"],
        }

        if memento_enabled:
            res_sum, turn_ai_messages = run_memento_turn(msg_content, user_id, thread_id)
        else:
            res_sum, turn_ai_messages = run_streaming_turn(sum_app, msg_content, config)
        if not memento_enabled:
            cost_rub = calculate_messages_cost_rub(turn_ai_messages, token_rates)
            cost_label = f"{cost_rub:.8f} RUB" if cost_rub is not None else "неизвестен"
            print(f"Расход DeepSeek по тарифам .env: {cost_label}")

        if handler is not None:
            trace_ids_sum.append(handler.last_trace_id)
            if handler.last_trace_id:
                if cost_rub is not None:
                    client.create_score(
                        name="provider_cost_rub",
                        value=cost_rub,
                        trace_id=handler.last_trace_id,
                        data_type="NUMERIC",
                        comment="DeepSeek estimate from configured RUB per-million-token rates",
                        metadata={"currency": "RUB", "provider": "DeepSeek"},
                    )
                print(f"Langfuse trace: {client.get_trace_url(trace_id=handler.last_trace_id)}")

        last_msg = res_sum["messages"][-1]
        if not getattr(last_msg, "content", None):
            print("Ответ агента завершён.")

        time.sleep(2)

    print("\n========== TOOL CALLS DEBUG ==========")
    for message in res_sum["messages"]:
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                print("\nВызов:", call["name"])
                print("Аргументы:", call["args"])

        elif isinstance(message, ToolMessage):
            print("\nРезультат инструмента:", message.name)
            print("Содержимое:", message.content)
            print("Статус:", getattr(message, "status", None))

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

    if not memento_enabled:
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
    if "close_runtime" in locals():
        close_runtime()
    if handler is not None:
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
