"""HTTP service that owns the scheduling agent and its persistent state."""

import asyncio
import json
import logging
import os
import secrets
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agent.runtime import close_runtime, create_graph
from src.database.migrations import upgrade_database
from src.observability.costs import calculate_messages_cost_rub, load_token_rates

load_dotenv()
logger = logging.getLogger("app.agent.api")


def _checkpoint_url() -> str:
    url = os.environ["DATABASE_URL"]
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def _config(thread_id: str, user_id: str) -> dict[str, Any]:
    session_id = f"{user_id}:{thread_id}"
    tags = ["session-08", "api"]
    if user_id.startswith("scenario-"):
        tags.append("eval")
    config: dict[str, Any] = {
        "run_name": "scheduling-agent/chat",
        "recursion_limit": 25,
        "configurable": {"thread_id": session_id, "user_id": user_id},
        "metadata": {
            "langfuse_session_id": session_id,
            "langfuse_user_id": user_id,
            "langfuse_tags": tags,
        },
    }
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler()]
    return config


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    token = os.getenv("API_TOKEN", "")
    if len(token) < 24:
        raise RuntimeError("Set API_TOKEN to a random string of at least 24 characters.")

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    logging.getLogger("app.agent").setLevel(log_level)
    logger.setLevel(log_level)
    app.state.token = token
    app.state.busy: set[str] = set()
    upgrade_database()

    async with AsyncExitStack() as stack:
        saver = await stack.enter_async_context(
            AsyncPostgresSaver.from_conn_string(_checkpoint_url())
        )
        await saver.setup()
        app.state.checkpointer = saver
        app.state.graph = create_graph(use_summary=True, checkpointer=saver)
        app.state.persistence = "postgres"
        logger.info("Agent API startup complete persistence=%s", app.state.persistence)
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse import get_client

            stack.callback(get_client().flush)
        try:
            yield
        finally:
            close_runtime()


app = FastAPI(title="Scheduling Agent API", lifespan=lifespan)


def authorize(authorization: str = Header(default="")) -> None:
    token = getattr(app.state, "token", "")
    if not secrets.compare_digest(authorization, f"Bearer {token}"):
        raise HTTPException(status_code=401, detail="Invalid API token")


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=12000)


class ResumeRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    interrupt_id: str
    decision: dict[str, Any]


def _event(kind: str, **fields: Any) -> str:
    return "data: " + json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n\n"


def _interrupts(snapshot: Any) -> list[Any]:
    return list(getattr(snapshot, "interrupts", ()) or ())


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "persistence": getattr(app.state, "persistence", "starting")}


@app.get("/state/{thread_id}", dependencies=[Depends(authorize)])
async def state(thread_id: str, user_id: str) -> dict[str, Any]:
    config = _config(thread_id, user_id)
    snapshot = await app.state.graph.aget_state(config)
    return {
        "messages": len(snapshot.values.get("messages", [])),
        "interrupts": [
            {"id": item.id, "value": item.value}
            for item in _interrupts(snapshot)
        ],
    }


@app.delete("/thread/{thread_id}", dependencies=[Depends(authorize)])
async def delete_thread(thread_id: str, user_id: str) -> dict[str, str]:
    key = f"{user_id}:{thread_id}"
    await app.state.checkpointer.adelete_thread(key)
    return {"status": "deleted"}


async def _stream(thread_id: str, body: ChatRequest, resume: bool = False,
                  interrupt_id: str | None = None, decision: dict[str, Any] | None = None):
    config = _config(thread_id, body.user_id)
    key = config["configurable"]["thread_id"]
    logger.info(
        "Agent API request received action=%s user=%s thread=%s chars=%d",
        "resume" if resume else "chat", body.user_id, thread_id, len(body.text),
    )
    if not resume and os.getenv("LOG_REQUEST_CONTENT", "false").lower() in {"1", "true", "yes", "on"}:
        logger.info("Agent API request text user=%s thread=%s text=%r", body.user_id, thread_id, body.text[:2000])
    if key in app.state.busy:
        raise HTTPException(status_code=409, detail="This conversation is busy; retry shortly.")
    app.state.busy.add(key)

    try:
        snapshot = await app.state.graph.aget_state(config)
        pending = _interrupts(snapshot)
        if resume:
            if len(pending) != 1 or pending[0].id != interrupt_id:
                raise HTTPException(status_code=409, detail="Approval is stale; fetch /state again.")
            allowed = pending[0].value.get("allowed_decisions", [])
            if decision is None or decision.get("type") not in allowed:
                raise HTTPException(status_code=422, detail="Decision is not allowed for this action.")
            input_value = Command(resume=decision)
        else:
            if pending:
                raise HTTPException(status_code=409, detail="Awaiting approval; fetch /state and resume.")
            input_value = {"messages": [HumanMessage(content=body.text)]}
    except BaseException:
        app.state.busy.discard(key)
        raise

    async def events():
        try:
            model_messages: dict[str, Any] = {}
            async for message, _metadata in app.state.graph.astream(
                input_value, config, stream_mode="messages"
            ):
                usage = getattr(message, "usage_metadata", None)
                message_id = getattr(message, "id", None)
                if usage and message_id:
                    model_messages[message_id] = message
                if getattr(message, "type", None) in {"ai", "AIMessageChunk"} and message.text:
                    yield _event("text", text=message.text)
                if getattr(message, "type", None) == "tool":
                    logger.info(
                        "Agent tool completed user=%s thread=%s tool=%s status=%s",
                        body.user_id, thread_id, getattr(message, "name", "unknown"),
                        getattr(message, "status", "success"),
                    )
                    yield _event(
                        "tool_result",
                        name=getattr(message, "name", "unknown"),
                        status=getattr(message, "status", "success"),
                        result=str(getattr(message, "content", ""))[:4000],
                    )
            snapshot = await app.state.graph.aget_state(config)
            for pause in _interrupts(snapshot):
                yield _event("interrupt", id=pause.id, value=pause.value)
            for handler in config.get("callbacks", []):
                trace_id = getattr(handler, "last_trace_id", None)
                if trace_id:
                    from langfuse import get_client

                    client = get_client()
                    cost_rub = calculate_messages_cost_rub(
                        model_messages.values(), load_token_rates()
                    )
                    if cost_rub is not None:
                        client.create_score(
                            name="provider_cost_rub",
                            value=cost_rub,
                            trace_id=trace_id,
                            data_type="NUMERIC",
                            comment="DeepSeek estimate from configured RUB per-million-token rates",
                            metadata={"currency": "RUB", "provider": "DeepSeek"},
                        )
                    trace_url = client.get_trace_url(trace_id=trace_id)
                    logger.info("Langfuse trace: %s", trace_url)
                    yield _event("trace", url=trace_url)
            total_tokens = sum(
                int((getattr(message, "usage_metadata", None) or {}).get("total_tokens", 0) or 0)
                for message in model_messages.values()
            )
            logger.info(
                "Agent API request completed user=%s thread=%s total_tokens=%d tool_calls=%d waiting=%s",
                body.user_id, thread_id, total_tokens,
                sum(1 for item in model_messages.values() if getattr(item, "tool_calls", None)),
                bool(_interrupts(snapshot)),
            )
            yield _event("usage", total_tokens=total_tokens)
            yield _event("done", waiting=bool(_interrupts(snapshot)))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Agent request failed for thread %s", key)
            yield _event("error", message="Agent failed. Check the API logs.")
        finally:
            app.state.busy.discard(key)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat/{thread_id}", dependencies=[Depends(authorize)])
async def chat(thread_id: str, body: ChatRequest):
    return await _stream(thread_id, body)


@app.post("/resume/{thread_id}", dependencies=[Depends(authorize)])
async def resume(thread_id: str, body: ResumeRequest):
    return await _stream(
        thread_id,
        ChatRequest(user_id=body.user_id, text="resume"),
        resume=True,
        interrupt_id=body.interrupt_id,
        decision=body.decision,
    )
