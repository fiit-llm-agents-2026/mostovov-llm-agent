# Run the Telegram bot with Docker

The Docker image uses Python 3.12 and installs the project dependencies,
including the binary PostgreSQL driver and PTB's webhook support. This avoids
using the machine-wide Python 3.9 shown in the earlier startup error. Current
python-telegram-bot 22.x and LangGraph's PostgreSQL checkpoint package require
Python 3.10 or newer.

Both launch modes use the same Telegram API client and Agent API in the
standalone `docker-compose.agent.yml` stack:

- `polling` is for local development and needs no public address.
- `webhook` is for a public server with a domain and HTTPS. Caddy terminates
  HTTPS and forwards requests to the bot container.

PostgreSQL data and agent memory persist in named Docker volumes. The agent
database is separate from the Langfuse Compose database.

## Configure the bot token

1. Open [@BotFather](https://t.me/BotFather), send `/newbot`, and copy the
   token it returns.
2. Copy `.env.example` to `.env` if you have not already done so. Add the
   Telegram token, API token, and your existing LLM settings:

   ```dotenv
   TELEGRAM_BOT_TOKEN=token_from_botfather
   API_TOKEN=long_random_secret_at_least_24_characters
   LLM_API_KEY=your_model_api_key
   LLM_BASE_URL=https://your-provider.example/v1
   MODEL_CHEAP=your_model_name
   ```

   Keep `.env` private and out of Git.

## Local polling

Run `start-agent-tg-local.cmd`, or use PowerShell from the repository root:

```powershell
docker compose -f docker-compose.agent.yml --profile polling up --build bot-polling
```

The first run builds the Python 3.12 image, starts PostgreSQL and the Agent
API, applies database migrations, initializes LangGraph checkpoint tables,
and starts the Telegram bot in polling mode. The bot sends requests to the
Agent API over the Compose network. Open your bot in Telegram and send `/start`.
Stop it with **Ctrl+C**. View logs with:

```powershell
docker compose -f docker-compose.agent.yml --profile polling logs -f bot-polling
```

The local database is available on `localhost:5434` for database inspection.

## Server webhook

The webhook bot uses the same Agent API connection as polling. The server needs
a domain whose DNS A/AAAA record points to it. Allow inbound
ports 80 and 443 through the host firewall. Set these values in `.env`:

```dotenv
WEBHOOK_DOMAIN=bot.example.com
TELEGRAM_WEBHOOK_URL=https://bot.example.com/telegram/webhook
TELEGRAM_WEBHOOK_PATH=telegram/webhook
TELEGRAM_WEBHOOK_SECRET=long_random_hex_value
AGENT_DB_PASSWORD=another_long_random_hex_value
```

Generate secrets with `openssl rand -hex 32`. Hex values are safe to use in
the database URL assembled by Compose. Then run `start-agent-tg-server.cmd`, or:

```powershell
docker compose -f docker-compose.agent.yml --profile webhook up --build bot-webhook webhook-proxy
```

Caddy requests and renews the HTTPS certificate, then proxies to the bot's
private port 8080. Telegram receives the public HTTPS URL; the webhook handler
also verifies `TELEGRAM_WEBHOOK_SECRET`. The URL path must match
`TELEGRAM_WEBHOOK_PATH`.

Before switching modes, stop the previous stack without removing its data:

```powershell
docker compose -f docker-compose.agent.yml --profile polling down
```

Use `--profile webhook` instead when stopping the webhook stack. Do not run
polling and webhook mode for the same bot token at the same time.

## Bot controls

- `/new` starts a separate chat and retains the previous thread.
- `/clear` deletes the active thread's checkpoint history and starts clean.
- `/end` ends the active chat; the next message starts a new one.
- `/status` and `/help` show the active chat and available commands.

The bot accepts private chats, keeps each Telegram user's data separate, and
shows tool activity in a temporary progress message before replacing it with
the answer.

## Optional Memento planner

The separate planner service uses the configured `MODEL_CHEAP` for the
meta-planning calls, retrieves labeled cases belonging to the current user,
and sends each subtask to the existing Agent API. Similarity search uses the
configured `EMBEDDING_MODEL`. Cases with a successful calendar/task write are
only made available after the thread has been idle for
`MEMENTO_IDLE_SECONDS` (30 minutes by default); failed or explicitly rejected
actions are recorded as negative cases. A read-only answer or silence by itself
does not create a positive case.

To run the bot through Memento, start the planner profile's bot service:

```powershell
docker compose -f docker-compose.agent.yml --profile planner up --build bot-memento
```

Compose also starts the Agent API and PostgreSQL dependencies. To test the
planner from `src/main.py`, start its API and Agent API:

```powershell
docker compose -f docker-compose.agent.yml --profile planner up --build -d --wait planner-api
```

Then run the terminal experiment through the Docker planner API:

```powershell
$env:MEMENTO_ENABLED = "true"
$env:MEMENTO_API_URL = "http://localhost:8109"
uv run python -m src.main
```

The terminal reports planner and executor token totals for each turn. Set
`MEMENTO_ENABLED=false` to keep using the direct graph path. The planner API is available at
`http://localhost:8109`; its case bank is stored in the application PostgreSQL
database and is isolated by user ID.



























Ниже команды для PowerShell из корня проекта. Перед запуском заполни .env: нужны ключ LLM, модель, токен Telegram, ключи Langfuse и API_TOKEN длиной не менее 24 символов. В Compose Langfuse использует настройки LANGFUSE_* из .env.

### Telegram polling + Memento + Langfuse

Сначала запусти Langfuse, затем бота с Memento-планировщиком:

docker compose up -d
docker compose -f docker-compose.agent.yml --profile planner up --build -d --wait bot-memento

Открой Langfuse на http://localhost:3000. bot-memento получает сообщения через Telegram polling, а запросы направляет через Planner API.

### Telegram polling + Langfuse, без Memento

docker compose up -d
docker compose -f docker-compose.agent.yml --profile remote up --build -d --wait bot-api

В этом режиме MEMENTO_ENABLED должен быть false в .env — это значение по умолчанию. bot-api использует Agent API напрямую. Контейнер API подключается к Langfuse по адресу LANGFUSE_DOCKER_URL, который в .env.example задан как http://host.docker.internal:3000.

Остановить соответствующий стек, сохранив данные:

docker compose -f docker-compose.agent.yml --profile planner down
docker compose -f docker-compose.agent.yml --profile remote down

### Запуск добавленных сценарных тестов

Тесты запускают граф агента напрямую, проверяют состояние базы и вызванные инструменты. Они используют временную SQLite-базу и настроенную LLM. Postgres, Langfuse и Memento для них не требуются.

$env:RUN_AGENT_SCENARIOS = "1"
uv run pytest tests/agent_scenarios -q
Remove-Item Env:RUN_AGENT_SCENARIOS

Это реальные вызовы LLM, они могут расходовать API-кредиты.

Текущие тесты не используют Memento. Установка MEMENTO_ENABLED=true или запуск Planner API не изменит их маршрут: они вызывают LangGraph напрямую. Проверить именно Memento можно через бота с профилем planner или через src/main.py с включённым MEMENTO_ENABLED.

### Отдельный запуск src/main.py без Memento

Подними базу приложения и Langfuse:

docker compose up -d
docker compose -f docker-compose.agent.yml up -d agent-postgres

Затем в другом терминале из корня проекта:

uv run python -m src.main

Проверь, что в .env для локального запуска задано LANGFUSE_HOST=http://localhost:3000 и DATABASE_URL указывает на локальную базу localhost:5434. В этом режиме MEMENTO_ENABLED должен быть false.

### src/main.py через Memento

Запусти Langfuse и сервис Planner вместе с Agent API:

docker compose up -d
docker compose -f docker-compose.agent.yml --profile planner up --build -d --wait planner-api

Затем запусти main.py из другого терминала:

$env:MEMENTO_ENABLED = "true"
$env:MEMENTO_API_URL = "http://localhost:8109"
uv run python -m src.main

main.py отправит запросы в Planner API; трейсы должен вернуть именно этот запуск. Когда закончишь, верни режим без Memento:

$env:MEMENTO_ENABLED = "false"
Remove-Item Env:MEMENTO_API_URL -ErrorAction SilentlyContinue

Обрати внимание: main.py запускает подготовленную демо-последовательность из generate_messages(), а не интерактивный Telegram-чат. Для защиты лучше до показа проверить, что в Langfuse открывается трейс этого запуска.
