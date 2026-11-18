# Session 8 — отдельные сервисы API и Telegram

## Архитектура

Вариант развёртывания разделён на `agent-api` и `bot-api`. API запускает существующий LangGraph, инструменты расписания, Postgres-чекпоинтер и Langfuse callback. Telegram-сервис только получает сообщения и вызывает API. Долгосрочная память остаётся SQLite и сохраняется в Docker volume `agent_memory_data`. Есть прямой запуск `src/main.py` для локальных экспериментов.

## Запуск

Из корня репозитория:

```bash
cp .env.example .env
# Заполнить LLM_API_KEY, LLM_BASE_URL, MODEL_CHEAP и TELEGRAM_BOT_TOKEN.
# Задать API_TOKEN случайной строкой минимум из 24 символов.
uv sync --frozen
docker compose -f docker-compose.agent.yml --profile remote up --build -d --wait
docker compose -f docker-compose.agent.yml --profile remote ps
```

Имя бота выводится при старте `bot-api` в журнале:

```bash
docker compose -f docker-compose.agent.yml --profile remote logs --tail=40 bot-api
```

При желании подключить локальный Langfuse, сначала запустить его из корня проекта командой `docker compose up -d`, затем задать `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` и `LANGFUSE_DOCKER_URL=http://host.docker.internal:3000` в `.env` и пересоздать API.

бот работатет @schedule_F_bot Time AI Agent_F
![alt text](image-2.png)