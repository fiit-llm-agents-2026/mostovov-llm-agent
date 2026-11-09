# Run the Telegram bot with Docker

The Docker image uses Python 3.12 and installs the project dependencies,
including the binary PostgreSQL driver and PTB's webhook support. This avoids
using the machine-wide Python 3.9 shown in the earlier startup error. Current
python-telegram-bot 22.x and LangGraph's PostgreSQL checkpoint package require
Python 3.10 or newer.

Both launch modes use the standalone `docker-compose.agent.yml` stack:

- `polling` is for local development and needs no public address.
- `webhook` is for a public server with a domain and HTTPS. Caddy terminates
  HTTPS and forwards requests to the bot container.

PostgreSQL data and agent memory persist in named Docker volumes. The agent
database is separate from the Langfuse Compose database.

## Configure the bot token

1. Open [@BotFather](https://t.me/BotFather), send `/newbot`, and copy the
   token it returns.
2. Copy `.env.example` to `.env` if you have not already done so. Add the
   token and your existing LLM settings:

   ```dotenv
   TELEGRAM_BOT_TOKEN=token_from_botfather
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

The first run builds the Python 3.12 image, starts the dedicated PostgreSQL
container, applies database migrations, initializes LangGraph checkpoint
tables, and starts polling. Open your bot in Telegram and send `/start`.
Stop it with **Ctrl+C**. View logs with:

```powershell
docker compose -f docker-compose.agent.yml --profile polling logs -f bot-polling
```

The local database is available on `localhost:5434` if you also want to run
`main.py` from a host Python environment. For that host process, set
`DATABASE_URL` to the `AGENT_DB_*` credentials and port in `.env`.

## Server webhook

The server needs a domain whose DNS A/AAAA record points to it. Allow inbound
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
