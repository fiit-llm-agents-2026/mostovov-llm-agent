import logging

from telegram import BotCommand
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.bot.handlers import (
    callback_menu,
    clear_chat,
    delete_decision,
    end_chat,
    error_handler,
    handle_message,
    help_command,
    new_chat,
    start,
    status,
)
from src.bot.session_service import TelegramSessionService
from src.database.session import get_default_session_factory

logger = logging.getLogger("app.bot")


async def _post_init(application: Application) -> None:
    await application.bot.set_my_commands([
        BotCommand("start", "Открыть помощника"),
        BotCommand("new", "Начать новый чат"),
        BotCommand("clear", "Удалить историю текущего чата"),
        BotCommand("end", "Завершить текущий чат"),
        BotCommand("status", "Показать состояние чата"),
        BotCommand("help", "Показать команды"),
    ])
    logger.info("Telegram bot started")


def create_application(token: str, graph: object, checkpointer: object) -> Application:
    """Build the private-chat bot application and attach shared services."""
    application = (
        ApplicationBuilder()
        .token(token)
        .concurrent_updates(False)
        .post_init(_post_init)
        .build()
    )
    application.bot_data["graph"] = graph
    application.bot_data["checkpointer"] = checkpointer
    application.bot_data["session_service"] = TelegramSessionService(get_default_session_factory())

    private_chat = filters.ChatType.PRIVATE
    application.add_handler(CommandHandler("start", start, filters=private_chat))
    application.add_handler(CommandHandler("help", help_command, filters=private_chat))
    application.add_handler(CommandHandler("new", new_chat, filters=private_chat))
    application.add_handler(CommandHandler("clear", clear_chat, filters=private_chat))
    application.add_handler(CommandHandler("end", end_chat, filters=private_chat))
    application.add_handler(CommandHandler("status", status, filters=private_chat))
    application.add_handler(CallbackQueryHandler(callback_menu, pattern=r"^chat:"))
    application.add_handler(CallbackQueryHandler(delete_decision, pattern=r"^delete:"))
    application.add_handler(
        MessageHandler(private_chat & filters.TEXT & ~filters.COMMAND, handle_message)
    )
    application.add_error_handler(error_handler)
    return application
