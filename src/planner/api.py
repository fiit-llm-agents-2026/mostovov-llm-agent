"""Optional HTTP meta-planner that orchestrates the existing agent executor."""

import asyncio
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import quote

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from src.database.migrations import upgrade_database
from src.database.session import get_default_session_factory
from src.planner.models import PlannerRun
from src.planner.service import close_idle_cases, resolve_memory_choice, resume_planner, run_planner

load_dotenv()
logger = logging.getLogger("app.planner.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    token = os.getenv("API_TOKEN", "")
    if len(token) < 24:
        raise RuntimeError("Set API_TOKEN to a random string of at least 24 characters.")
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    logging.getLogger("app.planner").setLevel(log_level)
    logger.setLevel(log_level)
    app.state.token = token
    app.state.busy = set()
    upgrade_database()
    idle_seconds = int(os.getenv("MEMENTO_IDLE_SECONDS", "1800"))
    task = asyncio.create_task(_idle_case_sweeper(idle_seconds))
    try:
        logger.info(
            "Planner API startup complete executor=%s idle_seconds=%d",
            os.getenv("AGENT_API_URL", "http://agent-api:8000"), idle_seconds,
        )
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse import get_client

            get_client().flush()


app = FastAPI(title="Memento Planner API", lifespan=lifespan)


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=12000)


class ResumeRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    interrupt_id: str
    decision: dict[str, Any]


class MemoryChoice(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    save: bool


def authorize(authorization: str = Header(default="")) -> None:
    token = getattr(app.state, "token", "")
    if not secrets.compare_digest(authorization, f"Bearer {token}"):
        raise HTTPException(status_code=401, detail="Invalid API token")


def _event(kind: str, **fields: Any) -> str:
    return "data: " + json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n\n"


async def _idle_case_sweeper(idle_seconds: int) -> None:
    while True:
        try:
            count = await asyncio.to_thread(close_idle_cases, idle_seconds)
            if count:
                logger.info("Promoted %d completed Memento cases after idle timeout", count)
        except Exception:
            logger.exception("Could not close idle Memento cases")
        await asyncio.sleep(min(60, max(5, idle_seconds // 6)))


@app.get("/health")
async def health() -> dict[str, str]:
    """Проверяет Planner API и доступность executor API."""
    executor_url = os.getenv("AGENT_API_URL", "http://agent-api:8000").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
            response = await client.get(f"{executor_url}/health")
            response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=503,
            detail=f"Agent API is unavailable at {executor_url}: {error}",
        ) from error
    return {"status": "ok", "executor": executor_url}


@app.get("/state/{thread_id}", dependencies=[Depends(authorize)])
async def state(thread_id: str, user_id: str) -> dict[str, Any]:
    """Возвращает состояние диалога и активное подтверждение, если planner ждёт решения."""
    with get_default_session_factory()() as session:
        row = session.scalar(select(PlannerRun).where(
            PlannerRun.user_id == user_id, PlannerRun.thread_id == thread_id
        ))
    pending = []
    if row and row.state.get("pending"):
        pending = [{"id": row.state.get("interrupt_id"), "value": {"details": "Планировщик ожидает подтверждение действия исполнителя."}}]
    return {"messages": 0, "interrupts": pending}


@app.delete("/thread/{thread_id}", dependencies=[Depends(authorize)])
async def clear(thread_id: str, user_id: str) -> dict[str, str]:
    """Удаляет состояние planner и связанный временный диалог executor."""
    with get_default_session_factory()() as session:
        row = session.scalar(select(PlannerRun).where(
            PlannerRun.user_id == user_id, PlannerRun.thread_id == thread_id
        ))
        executor_thread = row.state.get("executor_thread") if row else None
        if row:
            session.delete(row)
            session.commit()
    if executor_thread:
        base = os.getenv("AGENT_API_URL", "http://agent-api:8000").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
                await client.delete(
                    f"{base}/thread/{quote(executor_thread, safe='')}",
                    params={"user_id": user_id},
                    headers={"Authorization": f"Bearer {app.state.token}"},
                )
        except httpx.HTTPError:
            logger.exception("Could not clear planner executor thread")
    return {"status": "deleted"}


async def _stream(thread_id: str, body: ChatRequest, resume: ResumeRequest | None = None):
    key = f"{body.user_id}:{thread_id}"
    logger.info(
        "Memento API request received action=%s user=%s thread=%s chars=%d",
        "resume" if resume else "chat", body.user_id, thread_id, len(body.text),
    )
    if not resume and os.getenv("LOG_REQUEST_CONTENT", "false").lower() in {"1", "true", "yes", "on"}:
        logger.info("Memento request text user=%s thread=%s text=%r", body.user_id, thread_id, body.text[:2000])
    if key in app.state.busy:
        raise HTTPException(status_code=409, detail="This planner conversation is busy")
    app.state.busy.add(key)

    async def events():
        try:
            if resume:
                result = await resume_planner(body.user_id, thread_id, resume.interrupt_id, resume.decision)
            else:
                result = await run_planner(body.user_id, thread_id, body.text)
            logger.info(
                "Memento API request completed user=%s thread=%s planner_tokens=%d executor_tokens=%d tools=%d waiting=%s",
                body.user_id, thread_id, result.get("planner_tokens", 0),
                result.get("executor_tokens", 0), len(result.get("tools", [])),
                bool(result.get("interrupts")),
            )
            if result.get("text"):
                yield _event("text", text=result["text"])
            for pause in result.get("interrupts", []):
                yield _event("interrupt", id=pause.get("id"), value=pause.get("value", {}))
            yield _event(
                "planner_usage", total_tokens=result.get("planner_tokens", 0),
                executor_tokens=result.get("executor_tokens", 0),
                executor_tools=len(result.get("tools", [])),
                retrieved_cases=result.get("retrieved_cases", 0),
            )
            for trace_url in result.get("trace_urls", []):
                yield _event("trace", url=trace_url)
            if result.get("memory_id"):
                yield _event("memory_prompt", memory_id=result["memory_id"])
            yield _event("done", waiting=bool(result.get("interrupts")))
        except Exception as error:
            logger.exception("Memento planner failed for %s", key)
            if isinstance(error, ValueError):
                message = str(error)
            elif isinstance(error, httpx.HTTPStatusError):
                message = f"Agent API returned HTTP {error.response.status_code}. Check agent-api logs."
            elif isinstance(error, httpx.RequestError):
                executor_url = os.getenv("AGENT_API_URL", "http://agent-api:8000").rstrip("/")
                message = (
                    f"Planner could not reach agent-api at {executor_url}: {error}. "
                    "Check AGENT_API_URL and agent-api container health."
                )
            else:
                details = str(error).strip()
                message = f"Planner failed ({type(error).__name__}): {details[:300]}"
            yield _event("error", message=message)
        finally:
            app.state.busy.discard(key)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/chat/{thread_id}", dependencies=[Depends(authorize)])
async def chat(thread_id: str, body: ChatRequest):
    """Принимает запрос пользователя и потоково возвращает ответ planner и executor."""
    return await _stream(thread_id, body)


@app.post("/resume/{thread_id}", dependencies=[Depends(authorize)])
async def resume(thread_id: str, body: ResumeRequest):
    """Передаёт решение пользователя по подтверждению и потоково возвращает продолжение."""
    return await _stream(thread_id, ChatRequest(user_id=body.user_id, text="resume"), body)


@app.post("/memory/{memory_id}", dependencies=[Depends(authorize)])
async def memory_choice(memory_id: str, body: MemoryChoice):
    """Сохраняет предложенный кейс в память или отклоняет его по выбору пользователя."""
    found = await resolve_memory_choice(body.user_id, memory_id, body.save)
    if not found:
        raise HTTPException(status_code=404, detail="Memory choice is expired or already handled")
    return {"status": "saved" if body.save else "discarded"}
