import logging
import re
from datetime import datetime, timezone
from typing import Any

from fastembed import TextEmbedding
from sqlalchemy import or_, select, update

from src.database.session import get_default_session_factory, session_scope
from src.planner.models import PlannerCase, PlannerRun

logger = logging.getLogger("app.planner.repository")
_EMBEDDINGS: TextEmbedding | None = None


def _embeddings():
    """Загружает локальную мультиязычную модель для создания векторов текста."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = TextEmbedding(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
    return _EMBEDDINGS


def _cosine(left: list[float], right: list[float]) -> float:
    """Вычисляет cosine similarity двух векторов; для несовместимых векторов возвращает 0."""
    if len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = sum(a * a for a in left) ** 0.5
    norm_right = sum(b * b for b in right) ** 0.5
    return dot / (norm_left * norm_right) if norm_left and norm_right else 0.0


def get_similar_cases(user_id: str, task_text: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Находит top_k размеченных кейсов пользователя, наиболее похожих на запрос."""
    with session_scope(get_default_session_factory()) as session:
        rows = session.scalars(
            select(PlannerCase).where(
                PlannerCase.user_id == user_id,
                or_(PlannerCase.reward.is_not(None), PlannerCase.evidence == "user_saved"),
            )
        ).all()
        candidates = [
            (row.id, row.task_text, row.plan, row.outcome, row.reward, row.embedding)
            for row in rows
        ]
    if not candidates:
        return []

    encoder = _embeddings()
    stale = [row for row in candidates if not row[5] or len(row[5]) != 384]
    if stale:
        vectors = [vector.tolist() for vector in encoder.embed([row[1] for row in stale])]
        with session_scope(get_default_session_factory()) as session:
            for row, vector in zip(stale, vectors):
                session.execute(
                    update(PlannerCase).where(PlannerCase.id == row[0]).values(embedding=vector)
                )
        replacements = {row[0]: vector for row, vector in zip(stale, vectors)}
        candidates = [(*row[:5], replacements.get(row[0], row[5])) for row in candidates]

    query_vector = next(encoder.embed([task_text])).tolist()
    scored = [
        (_cosine(query_vector, embedding), task, plan, outcome, reward)
        for _, task, plan, outcome, reward, embedding in candidates
        if embedding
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


def touch_pending_cases(user_id: str, thread_id: str) -> None:
    """Обновляет время активности незавершённых успешных кейсов этого диалога."""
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
    """Помечает незавершённые кейсы диалога неуспешными, если пользователь исправляет результат."""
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
    """Подтверждает успех ожидающих кейсов без активности дольше idle_seconds и возвращает их число."""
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


def get_planner_run(user_id: str, thread_id: str) -> PlannerRun | None:
    """Загружает сохранённое состояние planner для пользователя и диалога."""
    with session_scope(get_default_session_factory()) as session:
        return session.scalar(
            select(PlannerRun).where(
                PlannerRun.user_id == user_id,
                PlannerRun.thread_id == thread_id,
            )
        )


def save_planner_run(user_id: str, thread_id: str, state: dict[str, Any] | None) -> None:
    """Сохраняет состояние planner или удаляет запись, если state равен None."""
    with session_scope(get_default_session_factory()) as session:
        row = session.scalar(
            select(PlannerRun).where(
                PlannerRun.user_id == user_id,
                PlannerRun.thread_id == thread_id,
            )
        )
        if state is None:
            if row:
                session.delete(row)
        elif row:
            row.state = state
            row.updated_at = datetime.now(timezone.utc)
        else:
            session.add(PlannerRun(user_id=user_id, thread_id=thread_id, state=state))


def find_pending_memory(user_id: str, memory_id: str) -> dict[str, Any] | None:
    """Находит и возвращает ожидающий выбор пользователя черновик памяти."""
    with session_scope(get_default_session_factory()) as session:
        rows = session.scalars(
            select(PlannerRun).where(PlannerRun.user_id == user_id)
        ).all()
        for row in rows:
            pending = (row.state or {}).get("pending_memories", [])
            match = next((item for item in pending if item.get("id") == memory_id), None)
            if match:
                return dict(match)
    return None


def apply_memory_choice(
    user_id: str,
    memory_id: str,
    save: bool,
    draft: dict[str, Any],
    vector: list[float] | None,
) -> bool:
    """Удаляет ожидающий выбор и атомарно сохраняет кейс, если пользователь согласился."""
    with session_scope(get_default_session_factory()) as session:
        rows = session.scalars(
            select(PlannerRun).where(PlannerRun.user_id == user_id)
        ).all()
        for row in rows:
            state = dict(row.state or {})
            pending = list(state.get("pending_memories", []))
            if not any(item.get("id") == memory_id for item in pending):
                continue
            state["pending_memories"] = [
                item for item in pending if item.get("id") != memory_id
            ]
            row.state = state
            if save:
                now = datetime.now(timezone.utc)
                session.add(
                    PlannerCase(
                        user_id=user_id,
                        thread_id=draft["thread_id"],
                        task_text=draft["task_text"],
                        plan=draft["plan"],
                        outcome=draft["outcome"],
                        reward=draft["reward"],
                        evidence=draft["evidence"],
                        embedding=vector,
                        created_at=now,
                        last_activity=now,
                    )
                )
            break
        else:
            return False

    if save:
        logger.info(
            "Memento case saved by user choice user=%s memory_id=%s reward=%s",
            user_id, memory_id, draft["reward"],
        )
    else:
        logger.info("Memento case declined by user user=%s memory_id=%s", user_id, memory_id)
    return True
