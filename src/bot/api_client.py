"""Authenticated streaming client for the separately running agent API."""

import json
import os
from urllib.parse import quote

import httpx
from dotenv import load_dotenv

load_dotenv()


def _base_url() -> str:
    if os.getenv("MEMENTO_ENABLED", "false").lower() in {"1", "true", "yes", "on"}:
        return os.getenv("MEMENTO_API_URL", "http://localhost:8109").rstrip("/")
    return os.getenv("AGENT_API_URL", "http://localhost:8108").rstrip("/")


def _headers() -> dict[str, str]:
    token = os.getenv("API_TOKEN", "")
    if not token:
        raise RuntimeError("API_TOKEN is missing from .env")
    return {"Authorization": f"Bearer {token}"}


async def _stream(path: str, payload: dict, thread_id: str) -> dict:
    answer: list[str] = []
    interrupts: list[dict] = []
    trace_url = None
    planner_tokens = 0
    executor_tokens = 0
    memory_id = None
    done = False
    timeout = 3600 if os.getenv("MEMENTO_ENABLED", "false").lower() in {"1", "true", "yes", "on"} else 180
    use_proxy = os.getenv("MEMENTO_ENABLED", "false").lower() not in {"1", "true", "yes", "on"}
    async with httpx.AsyncClient(timeout=timeout, trust_env=use_proxy) as client:
        async with client.stream(
            "POST",
            f"{_base_url()}/{path}/{quote(thread_id, safe='')}",
            json=payload,
            headers=_headers(),
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                if event["type"] == "text":
                    answer.append(event["text"])
                elif event["type"] == "interrupt":
                    interrupts.append(event)
                elif event["type"] == "trace":
                    trace_url = event.get("url")
                elif event["type"] == "planner_usage":
                    planner_tokens += int(event.get("total_tokens", 0) or 0)
                    executor_tokens += int(event.get("executor_tokens", 0) or 0)
                elif event["type"] == "memory_prompt":
                    memory_id = event.get("memory_id")
                elif event["type"] == "error":
                    raise RuntimeError(event["message"])
                elif event["type"] == "done":
                    done = True
    if not done:
        raise RuntimeError("API stream ended without a done event")
    return {
        "text": "".join(answer), "interrupts": interrupts, "trace_url": trace_url,
        "planner_tokens": planner_tokens, "executor_tokens": executor_tokens,
        "memory_id": memory_id,
    }


async def ask(thread_id: str, user_id: str, text: str) -> dict:
    return await _stream("chat", {"user_id": user_id, "text": text}, thread_id)


async def resume(thread_id: str, user_id: str, interrupt_id: str, decision: dict) -> dict:
    return await _stream(
        "resume",
        {"user_id": user_id, "interrupt_id": interrupt_id, "decision": decision},
        thread_id,
    )


async def state(thread_id: str, user_id: str) -> dict:
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(
            f"{_base_url()}/state/{quote(thread_id, safe='')}",
            params={"user_id": user_id},
            headers=_headers(),
        )
        response.raise_for_status()
        return response.json()


async def clear(thread_id: str, user_id: str) -> None:
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.delete(
            f"{_base_url()}/thread/{quote(thread_id, safe='')}",
            params={"user_id": user_id},
            headers=_headers(),
        )
        response.raise_for_status()


async def choose_memory(memory_id: str, user_id: str, save: bool) -> None:
    async with httpx.AsyncClient(timeout=600 if save else 30) as client:
        response = await client.post(
            f"{_base_url()}/memory/{quote(memory_id, safe='')}",
            json={"user_id": user_id, "save": save}, headers=_headers(),
        )
        response.raise_for_status()
