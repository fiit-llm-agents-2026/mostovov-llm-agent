from datetime import datetime, timedelta
import calendar


class TimeProvider:
    """
    Класс-провайдер временного контекста для ИИ-агента.
    Не привязан к хранимым данным (БД).
    """

    @staticmethod
    def get_current_time() -> str:
        """
        Returns the current date, time, and day of the week as a human-readable string.
        Use this tool whenever you need to know what time or day it is right now.
        """
        now = datetime.now()
        days = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница",
                "Суббота", "Воскресенье"]
        day_name = days[now.weekday()]
        return f"Текущее время: {now.strftime('%d.%m.%Y %H:%M:%S')}. Сегодня: {day_name}."

    @staticmethod
    def calculate_days_from_now(days_count: int) -> str:
        """
        Вычисляет дату, которая наступит через указанное количество дней (или была X дней назад, если передать отрицательное число).
        Пример: если нужно узнать дату 'через 3 дня', передайте days_count=3.
        """
        try:
            days = int(days_count)
            target_date = datetime.now() + timedelta(days=days)
            return f"Через {days} дн. будет дата: {target_date.strftime('%d.%m.%Y')}"
        except Exception as e:
            return f"Ошибка при расчете даты: {str(e)}"

    @staticmethod
    def get_days_in_month(year_month: str) -> str:
        """
        Returns the number of days in a specific month.
        Input format 'year_month' must be 'YYYY-MM' (e.g., '2026-02').
        Useful to verify if a date exists before scheduling.
        """
        try:
            year, month = map(int, year_month.split("-"))
            _, num_days = calendar.monthrange(year, month)
            return f"В месяце {year_month} ровно {num_days} дней."
        except Exception:
            return "Ошибка: Неверный формат ввода. Используйте строго 'YYYY-MM'."

    @staticmethod
    def get_remaining_hours_today() -> str:
        """
        Returns how many hours and minutes are left until the end of the current day.
        Useful for checking if there is enough time left today to complete a task.
        """
        now = datetime.now()
        end_of_day = datetime.combine(now.date(), datetime.max.time())
        remaining = end_of_day - now
        hours = remaining.seconds // 3600
        minutes = (remaining.seconds % 3600) // 60
        return f"До конца дня осталось {hours} ч. {minutes} мин."