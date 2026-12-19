# Archived bot implementation

These files implement the former Telegram bot that ran the agent graph in the
bot process. Docker now runs `src.bot.remote_main` for polling and webhook;
that bot calls the Agent API (and optionally the Planner API) over HTTP.

This directory is kept as a reference during the refactor and is not imported
or used by the application.
