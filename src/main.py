import matplotlib.pyplot as plt
import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langfuse import get_client

from src.database.migrations import upgrade_database

load_dotenv()

from src.agent.runtime import close_runtime, create_graph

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
    #     QUESTION = "Мне поставили пару на завтра на 12:50 полтора часа - запиши её в календарь, также на эту пару задали домашнее задание - настроить среду компьютера. Запиши это в мои задачи, дедлайн поставь время начала пары."

    messages = [
        # =====================================
        # ПОЛЬЗОВАТЕЛЬ A — ПЕРВЫЙ ЧАТ
        # =====================================

        {
            "user_id": "user_A",
            "thread_id": "user_A_chat_1",
            "text": (
                "Проверь что у тебя работают функции для задач. Поставь какую нибудь любую задачу, а следующим запросом попробуй её получить, потом попробуй удалить. И выведи мне результат"
            ),
        }
    ]

    return messages

if __name__ == "__main__":
    upgrade_database()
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

        if handler is not None:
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
    close_runtime()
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
