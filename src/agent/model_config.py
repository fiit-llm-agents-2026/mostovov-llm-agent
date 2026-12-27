import logging
import os
from typing import Any

from langchain.chat_models import init_chat_model

logger = logging.getLogger("app.agent.runtime")


def chat_model(size: str = "cheap", **kwargs: Any):
    """Create a chat model from the environment configuration."""
    name = os.environ[f"MODEL_{size.upper()}"]
    secret = os.environ["LLM_API_KEY"]
    reasoning_effort = os.getenv("LLM_REASONING_EFFORT")
    if reasoning_effort and "@reasoning_effort=" in name:
        logger.warning(
            "Ignoring LLM_REASONING_EFFORT because MODEL_%s already sets it in the model alias",
            size.upper(),
        )
    elif reasoning_effort:
        kwargs.setdefault("reasoning_effort", reasoning_effort)
    kwargs.setdefault("timeout", 120)
    kwargs.setdefault("max_tokens", 8192)
    if os.getenv("LLM_PROVIDER", "openai_compat") == "google_genai":
        return init_chat_model(f"google_genai:{name}", api_key=secret, **kwargs)
    return init_chat_model(
        f"openai:{name}", api_key=secret, base_url=os.environ["LLM_BASE_URL"], **kwargs
    )
