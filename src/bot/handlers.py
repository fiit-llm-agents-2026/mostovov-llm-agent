import asyncio
import logging
import os
import textwrap
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from src.observability.costs import calculate_messages_cost_rub, load_token_rates

logger = logging.getLogger("app.bot.handlers")

MENU = InlineKeyboardMarkup([
    [InlineKeyboardButton("🆕 Новый чат", callback_data="chat:new")],
    [InlineKeyboardButton("🧹 Очистить историю", callback_data="chat:clear")],
    [InlineKeyboardButton("⏹ Завершить чат", callback_data="chat:end")],
    [InlineKeyboardButton("❔ Команды", callback_data="chat:help")],
])

TOOL_LABELS = {
    "calendar_search_schedule": "🔎 Ищу события в календаре",
    "calendar_get_event_details": "📅 Загружаю подробности события",
    "calendar_add_event": "🗓 Добавляю событие в календарь",
    "calendar_delete_event": "🗑 Удаляю событие из календаря",
    "calendar_update_event_details": "✏️ Обновляю событие",
    "calendar_reschedule_event": "🔁 Переношу событие",
    "calendar_get_free_slots": "🕒 Проверяю свободные окна",
    "task_create": "📝 Создаю задачу",
    "task_list": "📋 Загружаю список задач",
    "task_complete": "✅ Отмечаю задачу выполненной",
    "task_update": "✏️ Обновляю задачу",
    "task_delete": "🗑 Удаляю задачу",
    "task_list_subtasks": "📋 Ищу подзадачи",
    "task_get_details": "🔎 Загружаю задачу",
    "task_list_by_date_range": "📅 Ищу задачи по дедлайнам",
    "time_get_current_time": "🕰 Уточняю текущую дату и время",
    "time_calculate_days_from_now": "🕰 Рассчитываю дату",
    "time_get_days_in_month": "🗓 Проверяю календарную дату",
    "time_get_remaining_hours_today": "🕰 Проверяю оставшееся время",
    "manage_memory": "🧠 Обновляю сохранённую память",
    "search_memory": "🧠 Ищу в сохранённой памяти",
}


def _services(context: ContextTypes.DEFAULT_TYPE) -> tuple[Any, Any, Any]:
    bot_data = context.application.bot_data
    return bot_data["graph"], bot_data["checkpointer"], bot_data["session_service"]


def _add_langfuse_callback(config: dict[str, Any]) -> None:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return
    try:
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler()]
    except Exception:
        logger.exception("Could not initialize Langfuse callback for Telegram request")


def _record_provider_cost_score(config: dict[str, Any], messages: list[Any]) -> float | None:
    cost_rub = calculate_messages_cost_rub(messages, load_token_rates())
    if cost_rub is None:
        return None
    handlers = config.get("callbacks", [])
    trace_id = next(
        (getattr(handler, "last_trace_id", None) for handler in handlers if getattr(handler, "last_trace_id", None)),
        None,
    )
    if trace_id is None:
        return cost_rub

    from langfuse import get_client

    client = get_client()
    client.create_score(
        name="provider_cost_rub",
        value=cost_rub,
        trace_id=trace_id,
        data_type="NUMERIC",
        comment="DeepSeek estimate from configured RUB per-million-token rates",
        metadata={"currency": "RUB", "provider": "DeepSeek"},
    )
    client.flush()
    return cost_rub


def _identity(update: Update) -> tuple[int, int]:
    user = update.effective_user
    chat = update.effective_chat
    if user is None or chat is None:
        raise ValueError("Telegram update has no user or chat")
    return user.id, chat.id


def _tool_progress(tool_call: dict[str, Any]) -> str:
    name = tool_call.get("name", "unknown")
    label = TOOL_LABELS.get(name, f"🔧 Вызываю инструмент {name}")
    args = tool_call.get("args") or {}
    details: list[str] = []
    if name in {"calendar_search_schedule", "calendar_get_free_slots", "task_list_by_date_range"}:
        for key in ("query", "date", "start_date", "end_date"):
            if args.get(key):
                details.append(str(args[key]))
    elif name in {"calendar_add_event", "task_create"}:
        if args.get("title"):
            details.append(str(args["title"]))
        if args.get("date") or args.get("deadline"):
            details.append(str(args.get("date") or args.get("deadline")))
    elif name == "calendar_reschedule_event":
        details.extend(str(args[key]) for key in ("new_date", "new_start_time", "new_end_time") if args.get(key))
    if details:
        label += ": " + " · ".join(details)
    return label[:350]


async def _edit_status(message: Any, text: str) -> None:
    try:
        await message.edit_text(text)
    except BadRequest as error:
        if "Message is not modified" not in str(error):
            raise


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    _, _, sessions = _services(context)
    thread_id = await asyncio.to_thread(sessions.get_or_create, user_id, chat_id)
    name = update.effective_user.first_name if update.effective_user else ""
    await update.effective_message.reply_text(
        f"Привет, {name}! Я помогу с расписанием, задачами и дедлайнами.\n\n"
        "Напиши, что нужно сделать. Я покажу, какие инструменты использую, а затем отправлю результат.\n\n"
        f"Активный чат: {thread_id[:8]}\nИспользуй /help, чтобы увидеть команды.",
        reply_markup=MENU,
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Команды бота:\n"
        "/new — начать отдельный чат, сохранив предыдущий\n"
        "/clear — удалить историю текущего чата\n"
        "/end — завершить чат; следующее сообщение начнёт новый\n"
        "/status — показать состояние чата\n"
        "/help — показать эту справку\n\n"
        "Можно отправить обычное текстовое сообщение, чтобы поговорить с агентом.",
        reply_markup=MENU,
    )


async def new_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    _, _, sessions = _services(context)
    thread_id, _ = await asyncio.to_thread(sessions.start_new, user_id, chat_id)
    await update.effective_message.reply_text(
        f"🆕 Начал новый чат. История предыдущего сохранена.\nID: {thread_id[:8]}",
        reply_markup=MENU,
    )


async def clear_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    _, checkpointer, sessions = _services(context)
    previous_thread_id = await asyncio.to_thread(sessions.get_or_create, user_id, chat_id)
    await asyncio.to_thread(checkpointer.delete_thread, previous_thread_id)
    thread_id, _ = await asyncio.to_thread(sessions.start_new, user_id, chat_id)
    await update.effective_message.reply_text(
        f"🧹 История чата удалена. Начали с чистого листа.\nID: {thread_id[:8]}",
        reply_markup=MENU,
    )


async def end_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    _, _, sessions = _services(context)
    await asyncio.to_thread(sessions.end, user_id, chat_id)
    await update.effective_message.reply_text(
        "👋 Чат завершён. Когда напишешь снова, я начну новый разговор.",
        reply_markup=MENU,
    )


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id, chat_id = _identity(update)
    _, _, sessions = _services(context)
    thread_id = await asyncio.to_thread(sessions.get_or_create, user_id, chat_id)
    await update.effective_message.reply_text(
        f"🟢 Чат активен · {thread_id[:8]}"
    )


async def callback_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None:
        return
    await query.answer()
    action = (query.data or "").partition(":")[2]
    if action == "new":
        user_id, chat_id = _identity(update)
        _, _, sessions = _services(context)
        thread_id, _ = await asyncio.to_thread(sessions.start_new, user_id, chat_id)
        await query.message.reply_text(
            f"🆕 Начал новый чат. История предыдущего сохранена.\nID: `{thread_id[:8]}`",
            parse_mode="Markdown", reply_markup=MENU,
        )
    elif action == "clear":
        await clear_chat(update, context)
    elif action == "help":
        await help_command(update, context)
    elif action == "end":
        user_id, chat_id = _identity(update)
        _, _, sessions = _services(context)
        await asyncio.to_thread(sessions.end, user_id, chat_id)
        await query.message.reply_text(
            "👋 Чат завершён. Следующее сообщение начнёт новый разговор.",
            reply_markup=MENU,
        )


async def _typing_loop(context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> None:
    while True:
        try:
            await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except TelegramError:
            logger.debug("Unable to send Telegram typing status", exc_info=True)
        await asyncio.sleep(4)


def _message_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text", "")) for block in content if isinstance(block, dict)
        ).strip()
    return str(content).strip()


async def _send_answer(update: Update, status_message: Any, answer: str) -> None:
    if len(answer) <= 4000:
        await _edit_status(status_message, f"✅ Готово\n\n{answer}")
        return
    await _edit_status(status_message, "✅ Готово. Ответ отправляю частями:")
    chunks = textwrap.wrap(answer, width=3900, break_long_words=True, break_on_hyphens=False)
    for chunk in chunks:
        await update.effective_message.reply_text(chunk)


async def delete_decision(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Resume a pending delete only after the same Telegram user chooses a decision."""
    query = update.callback_query
    if query is None or query.message is None:
        return
    await query.answer()
    user_id, chat_id = _identity(update)
    graph, _, sessions = _services(context)
    thread_id = await asyncio.to_thread(sessions.get_or_create, user_id, chat_id)
    config = {
        "configurable": {"thread_id": thread_id, "user_id": str(user_id)},
        "run_name": "telegram/chat",
        "recursion_limit": 20,
        "metadata": {
            "source": "telegram",
            "telegram_user_id": user_id,
            "langfuse_session_id": thread_id,
            "langfuse_user_id": str(user_id),
            "langfuse_tags": ["session-07", "telegram"],
        },
    }
    _add_langfuse_callback(config)
    try:
        snapshot = await asyncio.to_thread(graph.get_state, config)
        pending = [item.value for item in snapshot.interrupts]
        if not any(item.get("action") in {"delete_task", "delete_calendar_event"} for item in pending):
            await _edit_status(query.message, "Это подтверждение уже обработано или устарело.")
            return
        if query.data == "delete:edit":
            await _edit_status(
                query.message,
                "✍️ Напишите в чат комментарий или причину (агент учтет его вместо удаления):"
            )
            return

        previous_message_count = len(snapshot.values.get("messages", []))
        approved = query.data == "delete:approve"
        await _edit_status(query.message, "⏳ Удаляю запись…" if approved else "↩️ Удаление отменено.")
        decision_type = "approve" if approved else "reject"
        result = await asyncio.to_thread(
            graph.invoke,
            Command(resume={"type": decision_type}),
            config,
        )
        await asyncio.to_thread(
            _record_provider_cost_score,
            config,
            result["messages"][previous_message_count:],
        )
        answer = _message_text(result["messages"][-1])
        await _send_answer(update, query.message, answer or "Готово.")
    except Exception:
        logger.exception("Could not resume delete confirmation for Telegram user %s", user_id)
        await _edit_status(query.message, "⚠️ Не получилось обработать подтверждение. Проверь журналы приложения.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    incoming = update.effective_message
    if incoming is None or not incoming.text:
        return

    user_id, chat_id = _identity(update)
    graph, _, sessions = _services(context)
    thread_id = await asyncio.to_thread(sessions.get_or_create, user_id, chat_id)
    status_message = await incoming.reply_text("🔎 Разбираю запрос…")
    typing_task = asyncio.create_task(_typing_loop(context, chat_id))
    event_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    model_messages: list[Any] = []
    loop = asyncio.get_running_loop()
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id, "user_id": str(user_id)},
        "run_name": "telegram/chat",
        "recursion_limit": 20,
        "metadata": {
            "source": "telegram",
            "telegram_user_id": user_id,
            "langfuse_session_id": thread_id,
            "langfuse_user_id": str(user_id),
            "langfuse_tags": ["session-07", "telegram"],
        },
    }
    _add_langfuse_callback(config)
    # --- ПРОВЕРКА, ЖДЕТ ЛИ ГРАФ КОММЕНТАРИЙ ---
    try:
        snapshot = await asyncio.to_thread(graph.get_state, config)
        pending_interrupts = [item.value for item in
                              snapshot.interrupts] if snapshot and snapshot.interrupts else []

        # Проверяем, есть ли активный инвайт на удаление
        active_delete_interrupt = next(
            (item for item in pending_interrupts if
             item.get("action") in {"delete_task", "delete_calendar_event"}),
            None
        )

        if active_delete_interrupt:
            # Пользователь прислал текст в ответ на запрос удаления (это и есть комментарий!)
            comment_text = incoming.text.strip()
            status_message = await incoming.reply_text(
                f"✍️ Передаю комментарий агенту: «{comment_text}»")

            previous_message_count = len(snapshot.values.get("messages", []))
            typing_task = asyncio.create_task(_typing_loop(context, chat_id))
            try:
                result = await asyncio.to_thread(
                    graph.invoke,
                    Command(resume={"type": "edit", "comment": comment_text}),
                    config,
                )
                await asyncio.to_thread(
                    _record_provider_cost_score,
                    config,
                    result["messages"][previous_message_count:],
                )
                answer = _message_text(result["messages"][-1])
                await _send_answer(update, status_message, answer or "Готово.")
            finally:
                typing_task.cancel()
                try:
                    await typing_task
                except asyncio.CancelledError:
                    pass
            return  # Выходим, так как обработали инвайт комментарием
    except Exception:
        logger.exception("Error checking pending interrupts for user %s", user_id)
    # --------------------------------------------------------
    def run_graph() -> None:
        try:
            for update_chunk in graph.stream(
                {"messages": [HumanMessage(content=incoming.text)]},
                config=config,
                stream_mode="updates",
            ):
                loop.call_soon_threadsafe(event_queue.put_nowait, ("update", update_chunk))
        except Exception as error:
            loop.call_soon_threadsafe(event_queue.put_nowait, ("error", error))
        finally:
            loop.call_soon_threadsafe(event_queue.put_nowait, ("done", None))

    graph_task = asyncio.create_task(asyncio.to_thread(run_graph))
    answer = ""
    failure: Exception | None = None
    awaiting_delete_confirmation = False
    try:
        while True:
            kind, value = await event_queue.get()
            if kind == "done":
                break
            if kind == "error":
                failure = value
                continue
            if "__interrupt__" in value:
                pause = value["__interrupt__"][0].value
                action = pause.get("action")
                if action in {"delete_task", "delete_calendar_event"}:
                    awaiting_delete_confirmation = True
                    title = "задачу" if action == "delete_task" else "событие календаря"
                    keyboard = InlineKeyboardMarkup([
                        [
                            InlineKeyboardButton("✅ Удалить",
                                                 callback_data="delete:approve"),
                            InlineKeyboardButton("↩️ Отмена",
                                                 callback_data="delete:reject"),
                        ],
                        [
                            InlineKeyboardButton(
                                "✏️ Изменить (написать комментарий)",
                                callback_data="delete:edit")
                        ]
                    ])
                    await status_message.edit_text(
                        f"Подтвердите удаление ({title}):\n{pause.get('details', '')}",
                        reply_markup=keyboard,
                    )
                continue
            for node_result in value.values():
                if not isinstance(node_result, dict):
                    continue
                for message in node_result.get("messages", []):
                    if not isinstance(message, AIMessage):
                        continue
                    model_messages.append(message)
                    if message.tool_calls:
                        for call in message.tool_calls:
                            await _edit_status(status_message, _tool_progress(call))
                    else:
                        candidate = _message_text(message)
                        if candidate:
                            answer = candidate
        await graph_task
        if failure is not None:
            raise failure
        cost_rub = await asyncio.to_thread(
            _record_provider_cost_score,
            config,
            model_messages,
        )
        if cost_rub is not None:
            logger.info("Estimated DeepSeek cost for Telegram trace: %.8f RUB", cost_rub)
        if awaiting_delete_confirmation:
            return
        if not answer:
            raise RuntimeError("Agent completed without a text response")
        await _send_answer(update, status_message, answer)
    except Exception:
        logger.exception("Agent request failed for Telegram user %s", user_id)
        try:
            await _edit_status(
                status_message,
                "⚠️ Не получилось обработать запрос. Проверь подключение к модели и базе данных и попробуй ещё раз.",
            )
        except TelegramError:
            logger.exception("Could not send failure status to Telegram user %s", user_id)
    finally:
        typing_task.cancel()
        try:
            await typing_task
        except asyncio.CancelledError:
            pass


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled Telegram update error", exc_info=context.error)
