import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenRates:
    input_rub_per_million: float | None
    cached_input_rub_per_million: float | None
    output_rub_per_million: float | None


def load_token_rates(environ: Mapping[str, str] | None = None) -> TokenRates:
    """Read optional DeepSeek prices; a blank price stays unknown, never zero."""
    values = os.environ if environ is None else environ

    def read_price(key: str) -> float | None:
        raw = values.get(key, "").strip()
        if not raw:
            return None
        price = float(raw)
        if not math.isfinite(price) or price < 0:
            raise ValueError(f"{key} must be a finite non-negative price")
        return price

    return TokenRates(
        input_rub_per_million=read_price("DEEPSEEK_INPUT_RUB_PER_MILLION"),
        cached_input_rub_per_million=read_price("DEEPSEEK_CACHED_INPUT_RUB_PER_MILLION"),
        output_rub_per_million=read_price("DEEPSEEK_OUTPUT_RUB_PER_MILLION"),
    )


def calculate_cost_rub(
    *,
    input_tokens: int | None,
    cached_input_tokens: int | None,
    output_tokens: int | None,
    rates: TokenRates,
) -> float | None:
    counts = (input_tokens, cached_input_tokens, output_tokens)
    if any(count is None for count in counts):
        return None
    if any(not isinstance(count, int) or isinstance(count, bool) or count < 0 for count in counts):
        raise ValueError("Token counts must be non-negative integers")
    if cached_input_tokens > input_tokens:
        raise ValueError("Cached input tokens cannot exceed total input tokens")

    regular_input_tokens = input_tokens - cached_input_tokens
    components = (
        (regular_input_tokens, rates.input_rub_per_million),
        (cached_input_tokens, rates.cached_input_rub_per_million),
        (output_tokens, rates.output_rub_per_million),
    )
    if any(tokens and price is None for tokens, price in components):
        return None
    return sum(tokens * (price or 0.0) for tokens, price in components) / 1_000_000


def _cached_input_tokens(message: Any, usage: Mapping[str, Any]) -> int:
    input_details = usage.get("input_token_details") or {}
    if isinstance(input_details, Mapping):
        for key in ("cache_read", "cached_tokens", "cache_read_input_tokens"):
            if key in input_details:
                return input_details[key]

    token_usage = (getattr(message, "response_metadata", {}) or {}).get("token_usage", {})
    prompt_details = token_usage.get("prompt_tokens_details", {}) if isinstance(token_usage, Mapping) else {}
    return prompt_details.get("cached_tokens", 0) if isinstance(prompt_details, Mapping) else 0


def calculate_messages_cost_rub(messages: Iterable[Any], rates: TokenRates) -> float | None:
    """Sum known AI-message costs; unknown usage or required prices stay unknown."""
    costs: list[float] = []
    found_generation = False
    for message in messages:
        if getattr(message, "type", None) not in {"ai", "AIMessageChunk"}:
            continue
        found_generation = True
        usage = getattr(message, "usage_metadata", None)
        if not isinstance(usage, Mapping):
            return None
        cost = calculate_cost_rub(
            input_tokens=usage.get("input_tokens"),
            cached_input_tokens=_cached_input_tokens(message, usage),
            output_tokens=usage.get("output_tokens"),
            rates=rates,
        )
        if cost is None:
            return None
        costs.append(cost)
    return sum(costs) if found_generation else None
