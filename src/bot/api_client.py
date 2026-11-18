"""Authenticated streaming client for the separately running agent API."""

import json
import os
from urllib.parse import quote

import httpx
from dotenv import load_dotenv

load_dotenv()


def _base_url() -> str:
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
    done = False
    async with httpx.AsyncClient(timeout=180) as client:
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
                elif event["type"] == "error":
                    raise RuntimeError(event["message"])
                elif event["type"] == "done":
                    done = True
    if not done:
        raise RuntimeError("API stream ended without a done event")
    return {"text": "".join(answer), "interrupts": interrupts, "trace_url": trace_url}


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
