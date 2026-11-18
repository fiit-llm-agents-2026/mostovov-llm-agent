import pytest

from src.observability.costs import TokenRates, calculate_cost_rub, load_token_rates


def test_cost_uses_new_cached_and_output_rates():
    rates = TokenRates(
        input_rub_per_million=10.68,
        cached_input_rub_per_million=0,
        output_rub_per_million=21.36,
    )

    cost = calculate_cost_rub(
        input_tokens=3291,
        cached_input_tokens=1792,
        output_tokens=573,
        rates=rates,
    )

    assert cost == pytest.approx((1499 / 1_000_000 * 10.68) + (573 / 1_000_000 * 21.36))


def test_missing_required_price_does_not_become_zero():
    rates = TokenRates(
        input_rub_per_million=None,
        cached_input_rub_per_million=0,
        output_rub_per_million=21.36,
    )

    assert calculate_cost_rub(
        input_tokens=100,
        cached_input_tokens=0,
        output_tokens=20,
        rates=rates,
    ) is None


def test_missing_cache_price_means_unknown_when_cache_was_used():
    rates = TokenRates(10.68, None, 21.36)

    assert calculate_cost_rub(
        input_tokens=100,
        cached_input_tokens=40,
        output_tokens=20,
        rates=rates,
    ) is None


def test_blank_environment_price_stays_unknown():
    rates = load_token_rates({
        "DEEPSEEK_INPUT_RUB_PER_MILLION": "",
        "DEEPSEEK_CACHED_INPUT_RUB_PER_MILLION": "0",
        "DEEPSEEK_OUTPUT_RUB_PER_MILLION": "21.36",
    })

    assert rates.input_rub_per_million is None
    assert rates.cached_input_rub_per_million == 0
    assert rates.output_rub_per_million == 21.36
