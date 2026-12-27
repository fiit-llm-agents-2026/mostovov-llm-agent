import json
import logging
import os
from typing import Any

import httpx

logger = logging.getLogger("app.planner.executor")


async def agent_request(
    path: str, thread_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Call the executor API and collect its streamed response events."""
    base_url = os.getenv("AGENT_API_URL", "http://agent-api:8000").rstrip("/")
    token = os.getenv("API_TOKEN", "")
    answer: list[str] = []
    interrupts: list[dict[str, Any]] = []
    tool_events: list[dict[str, Any]] = []
    trace_urls: list[str] = []
    executor_tokens = 0
    logger.info(
        "Memento executor request started path=%s thread=%s endpoint=%s",
        path, thread_id, base_url,
    )
    async with httpx.AsyncClient(timeout=240, trust_env=False) as client:
        async with client.stream(
            "POST", f"{base_url}/{path}/{thread_id}", json=payload,
            headers={"Authorization": f"Bearer {token}"},
        ) as response:
            logger.info(
                "Memento executor HTTP response status=%s thread=%s",
                response.status_code, thread_id,
            )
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
                    logger.error(
                        "Memento executor returned error thread=%s message=%s",
                        thread_id, event.get("message"),
                    )
                    raise RuntimeError(event.get("message", "Agent executor failed"))
    logger.info(
        "Memento executor request completed thread=%s tool_count=%d total_tokens=%d interrupted=%s",
        thread_id, len(tool_events), executor_tokens, bool(interrupts),
    )
    return {
        "text": "".join(answer), "interrupts": interrupts, "tools": tool_events,
        "trace_urls": trace_urls, "executor_tokens": executor_tokens,
    }


async def delete_agent_thread(user_id: str, thread_id: str) -> None:
    """Delete the temporary executor thread after a completed planner step."""
    base_url = os.getenv("AGENT_API_URL", "http://agent-api:8000").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.delete(
                f"{base_url}/thread/{thread_id}", params={"user_id": user_id},
                headers={"Authorization": f"Bearer {os.getenv('API_TOKEN', '')}"},
            )
            response.raise_for_status()
    except httpx.HTTPError:
        logger.warning(
            "Could not delete temporary executor thread %s", thread_id, exc_info=True
        )
