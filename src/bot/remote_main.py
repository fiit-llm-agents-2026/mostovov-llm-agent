"""Telegram bot client for the Agent API and optional Planner API."""

import argparse
import asyncio
import logging
import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.bot.api_client import ask, choose_memory, clear, resume, state
from src.bot.session_service import TelegramSessionService
from src.database.session import get_default_session_factory

load_dotenv()
logger = logging.getLogger("app.bot.remote")


def _identity(update: Update) -> tuple[int, int]:
    if update.effective_user is None or update.effective_chat is None:
        raise ValueError("Telegram update has no user or chat")
    return update.effective_user.id, update.effective_chat.id


def _services(context: ContextTypes.DEFAULT_TYPE) -> TelegramSessionService:
    return context.application.bot_data["sessions"]


async def _send_result(message, result: dict) -> None:
    text = result.get("text", "").strip()
    if text:
        for start in range(0, len(text), 3900):
            await message.reply_text(text[start:start + 3900])
    if result.get("trace_url"):
        logger.info("Langfuse trace: %s", result["trace_url"])
    if result.get("planner_tokens") or result.get("executor_tokens"):
        logger.info(
            "Memento token usage: planner=%s executor=%s",
            result.get("planner_tokens", 0), result.get("executor_tokens", 0),
        )
    if result.get("memory_id"):
        memory_id = result["memory_id"]
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("💾 Сохранить в Memento", callback_data=f"memory:yes:{memory_id}"),
            InlineKeyboardButton("Не сохранять", callback_data=f"memory:no:{memory_id}"),
        ]])
        await message.reply_text("Сохранить этот запрос и результат в память Memento?", reply_markup=keyboard)
    for pause in result.get("interrupts", []):
        value = pause.get("value", {})
        details = value.get("details", "Проверьте действие перед подтверждением.")
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("✅ Подтвердить", callback_data=f"decision:approve:{pause['id']}"),
                InlineKeyboardButton("↩️ Отклонить", callback_data=f"decision:reject:{pause['id']}"),
            ],
            [InlineKeyboardButton("✏️ Изменить", callback_data=f"decision:edit:{pause['id']}")],
        ])
        await message.reply_text(f"Ожидается подтверждение действия:\n{details}", reply_markup=keyboard)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    thread_id = await asyncio.to_thread(_services(context).get_or_create, user_id, chat_id)
    await update.effective_message.reply_text(
        "Привет! Я помогу с расписанием, задачами и дедлайнами. "
        f"Активный чат: {thread_id[:8]}. Используй /help для списка команд."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "/new — новый чат, сохранив предыдущий\n"
        "/clear — удалить историю активного чата\n"
        "/end — завершить чат\n/status — показать активный чат\n/help — справка"
    )


async def new_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    thread_id, _ = await asyncio.to_thread(_services(context).start_new, user_id, chat_id)
    await update.effective_message.reply_text(f"Начал новый чат. ID: {thread_id[:8]}")


async def clear_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    sessions = _services(context)
    old_thread = await asyncio.to_thread(sessions.get_or_create, user_id, chat_id)
    try:
        await clear(old_thread, str(user_id))
    except Exception:
        logger.exception("Could not clear API thread")
        await update.effective_message.reply_text("Не удалось удалить историю чата. Проверь логи API.")
        return
    new_thread, _ = await asyncio.to_thread(sessions.start_new, user_id, chat_id)
    await update.effective_message.reply_text(f"История удалена. Новый чат: {new_thread[:8]}")


async def end_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    await asyncio.to_thread(_services(context).end, user_id, chat_id)
    await update.effective_message.reply_text("Чат завершён. Следующее сообщение начнёт новый.")


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    thread_id = await asyncio.to_thread(_services(context).get_or_create, user_id, chat_id)
    await update.effective_message.reply_text(f"Чат активен · {thread_id[:8]}")


async def _typing(context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> None:
    while True:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        await asyncio.sleep(4)


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_message is None or not update.effective_message.text:
        return
    if update.effective_chat.type != "private":
        await update.effective_message.reply_text("Напиши боту в личный чат, чтобы история была только твоей.")
        return

    user_id, chat_id = _identity(update)
    thread_id = await asyncio.to_thread(_services(context).get_or_create, user_id, chat_id)
    pending_edit = context.user_data.pop("pending_edit", None)
    typing_task = asyncio.create_task(_typing(context, chat_id))
    try:
        if pending_edit:
            pending_thread, interrupt_id = pending_edit
            if pending_thread != thread_id:
                await update.effective_message.reply_text("Активный чат изменился; запроси действие заново.")
                return
            result = await resume(
                thread_id, str(user_id), interrupt_id,
                {"type": "edit", "comment": update.effective_message.text},
            )
        else:
            result = await ask(thread_id, str(user_id), update.effective_message.text)
        await _send_result(update.effective_message, result)
    except Exception:
        logger.exception("Telegram request to agent API failed")
        await update.effective_message.reply_text("Не удалось получить ответ. Проверь логи API и бота.")
    finally:
        typing_task.cancel()
        try:
            await typing_task
        except asyncio.CancelledError:
            pass


async def decision(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or query.message is None:
        return
    await query.answer()
    user_id, chat_id = _identity(update)
    _, action, interrupt_id = (query.data or "").split(":", 2)
    thread_id = await asyncio.to_thread(_services(context).get_or_create, user_id, chat_id)
    if action == "edit":
        context.user_data["pending_edit"] = (thread_id, interrupt_id)
        await query.message.reply_text("Напиши, как изменить действие. Сообщение будет отправлено агенту.")
        return
    try:
        current = await state(thread_id, str(user_id))
        if not any(item["id"] == interrupt_id for item in current["interrupts"]):
            await query.message.reply_text("Это подтверждение уже обработано или устарело.")
            return
        result = await resume(thread_id, str(user_id), interrupt_id, {"type": action})
    except Exception:
        logger.exception("Could not resume agent action")
        await query.message.reply_text(
            "Не удалось получить подтверждение результата. Проверь расписание перед повтором действия."
        )
        return

    try:
        await query.message.edit_reply_markup(reply_markup=None)
    except TelegramError:
        # The executor may already have committed its changes. A Telegram
        # timeout while clearing the button must not report the action as failed.
        logger.warning("Action resumed, but Telegram could not clear its confirmation buttons", exc_info=True)
    try:
        await _send_result(query.message, result)
    except TelegramError:
        logger.exception("Action resumed, but Telegram could not deliver the result message")


async def memory_choice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or query.message is None:
        return
    await query.answer()
    user_id, _ = _identity(update)
    _, choice, memory_id = (query.data or "").split(":", 2)
    try:
        await choose_memory(memory_id, str(user_id), choice == "yes")
        await query.edit_message_text(
            "Сохранено в память Memento." if choice == "yes" else "Не сохраняю этот запрос."
        )
    except Exception:
        logger.exception("Could not apply Memento memory choice")
        await query.message.reply_text("Не удалось обновить память Memento. Проверь логи planner-api.")


async def post_init(application: Application) -> None:
    application.bot_data["sessions"] = TelegramSessionService(get_default_session_factory())
    identity = await application.bot.get_me()
    await application.bot.set_my_commands([
        BotCommand("start", "Открыть помощника"),
        BotCommand("help", "Справка"),
        BotCommand("new", "Начать новый чат"),
        BotCommand("clear", "Удалить историю чата"),
        BotCommand("end", "Завершить чат"),
        BotCommand("status", "Показать активный чат"),
    ])
    logger.info("Telegram bot: @%s", identity.username)
    logger.info("Agent API URL: %s", os.getenv("AGENT_API_URL", "http://localhost:8108"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Telegram API client")
    parser.add_argument(
        "--mode", choices=("polling", "webhook"),
        default=os.getenv("BOT_MODE", "polling"),
        help="Telegram update transport",
    )
    mode = parser.parse_args().mode
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    # Telegram's API token is part of the request URL, so avoid logging HTTPX URLs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing from .env")
    application = (
        ApplicationBuilder()
        .token(token)
        .concurrent_updates(False)
        .post_init(post_init)
        .build()
    )
    private_chat = filters.ChatType.PRIVATE
    application.add_handler(CommandHandler("start", start, filters=private_chat))
    application.add_handler(CommandHandler("help", help_command, filters=private_chat))
    application.add_handler(CommandHandler("new", new_chat, filters=private_chat))
    application.add_handler(CommandHandler("clear", clear_chat, filters=private_chat))
    application.add_handler(CommandHandler("end", end_chat, filters=private_chat))
    application.add_handler(CommandHandler("status", status, filters=private_chat))
    application.add_handler(CallbackQueryHandler(decision, pattern=r"^decision:"))
    application.add_handler(CallbackQueryHandler(memory_choice, pattern=r"^memory:"))
    application.add_handler(MessageHandler(private_chat & filters.TEXT & ~filters.COMMAND, on_message))
    if mode == "polling":
        application.run_polling(allowed_updates=Update.ALL_TYPES)
        return

    webhook_url = os.getenv("TELEGRAM_WEBHOOK_URL", "").strip()
    webhook_secret = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
    webhook_path = os.getenv("TELEGRAM_WEBHOOK_PATH", "telegram/webhook").strip("/")
    parsed_url = urlparse(webhook_url)
    if parsed_url.scheme != "https" or not parsed_url.netloc:
        raise RuntimeError("TELEGRAM_WEBHOOK_URL must be a public https URL")
    if parsed_url.path.strip("/") != webhook_path:
        raise RuntimeError("The path in TELEGRAM_WEBHOOK_URL must match TELEGRAM_WEBHOOK_PATH")
    if not webhook_secret:
        raise RuntimeError("TELEGRAM_WEBHOOK_SECRET is required in webhook mode")
    application.run_webhook(
        listen=os.getenv("TELEGRAM_WEBHOOK_LISTEN", "0.0.0.0"),
        port=int(os.getenv("TELEGRAM_WEBHOOK_PORT", "8080")),
        url_path=webhook_path,
        webhook_url=webhook_url,
        secret_token=webhook_secret,
        allowed_updates=Update.ALL_TYPES,
    )


if __name__ == "__main__":
    main()
