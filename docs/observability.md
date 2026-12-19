# Provider usage and RUB cost in Langfuse

The LangChain callback records model usage. DeepSeek/Polza costs are calculated
locally because Langfuse's built-in model prices and cost totals are USD-based.
The app attaches the RUB estimate to each Langfuse trace as the numeric score
`provider_cost_rub`.

Set per-million-token rates in `.env`:

```dotenv
DEEPSEEK_INPUT_RUB_PER_MILLION=10.68
DEEPSEEK_CACHED_INPUT_RUB_PER_MILLION=0
DEEPSEEK_OUTPUT_RUB_PER_MILLION=21.36
```

The cached-input rate is explicitly `0` to reproduce the supplied estimate,
which excludes the 1,792 cached tokens. Replace it with the provider's actual
rate if cached tokens are billed. If a required rate is blank, the app leaves
the estimate unknown instead of treating the missing price as zero. The same
happens when token usage is missing.

For the supplied counts, the estimate is
`1499 / 1,000,000 * 10.68 + 573 / 1,000,000 * 21.36 = 0.0282456 RUB`.
The score is separate from Langfuse's built-in `Total Cost` field, which is
reported in USD.

The calculation is covered by a repository test:

```bash
uv run pytest tests/test_observability_costs.py -q
```
