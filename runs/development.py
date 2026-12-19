import matplotlib.pyplot as plt
from langfuse import Langfuse
import os
from dotenv import load_dotenv

load_dotenv()

langfuse = Langfuse(
    public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
    secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    host=os.environ.get(
        "LANGFUSE_HOST",
        "https://cloud.langfuse.com"
    ),
)


def get_tokens_for_thread(thread_id):
    response = langfuse.api.legacy.observations_v1.get_many(
        type="GENERATION",
        limit=100
    )

    print(f"Всего GENERATION observations: {len(response.data)}")

    matched = []

    for obs in response.data:
        metadata = obs.metadata or {}

        print(
            "name =", obs.name,
            "| metadata =", metadata
        )

        if metadata.get("thread_id") == thread_id:
            matched.append(obs)

    print(
        f"Для thread_id={thread_id} найдено: {len(matched)}"
    )

    matched.sort(key=lambda x: x.start_time)

    token_history = []

    for obs in matched:
        usage = obs.usage

        print("\nObservation:", obs.name)
        print("usage:", usage)

        if usage is None:
            token_history.append(0)
            continue

        total = getattr(usage, "total", None)

        if total is None:
            total = getattr(usage, "total_tokens", None)

        token_history.append(total or 0)

    return token_history

# ВАЖНО: должны быть разные session_id
session_full = "test-session-full"
session_sum = "test-session-sum"

print(
    f"Загрузка данных для "
    f"{session_full} и {session_sum}..."
)

try:
    tokens_full = get_tokens_for_thread(session_full)
    tokens_sum = get_tokens_for_thread(session_sum)

    print(f"Найдено generations Full: {len(tokens_full)}")
    print(f"Найдено generations Sum: {len(tokens_sum)}")

    print("Full:", tokens_full)
    print("Sum:", tokens_sum)

    plt.figure(figsize=(12, 6))

    plt.plot(
        range(1, len(tokens_full) + 1),
        tokens_full,
        label="Без суммаризации (Full)",
        marker="o",
    )

    plt.plot(
        range(1, len(tokens_sum) + 1),
        tokens_sum,
        label="С суммаризацией (Sum)",
        marker="x",
        linestyle="--",
    )

    plt.title("Потребление токенов")
    plt.xlabel("Номер вызова LLM")
    plt.ylabel("Количество токенов")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"Ошибка при работе с API Langfuse: {e}")
    raise