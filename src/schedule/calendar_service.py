import json
import os


class CalendarService:
    def __init__(self, json_path: str):
        self.json_path = json_path
        if not os.path.exists(json_path):
            self.events = []
        else:
            with open(json_path, "r", encoding="utf-8") as f:
                self.events = json.load(f)

    def find_events(self, query: str) -> str:
        """
        Ищет события по ключевому слову, дате (например, '2026-10-08')
        или названию и возвращает список найденных ID и краткую сводку.
        """
        q = query.strip().lower()
        results = []
        for ev in self.events:
            match_date = q in ev["date"].lower()
            match_title = q in ev["title"].lower()
            match_desc = q in ev["description"].lower()
            match_tags = any(q in tag.lower() for tag in ev["tags"])

            if match_date or match_title or match_desc or match_tags:
                results.append(
                    f"ID: {ev['id']} | Дата: {ev['date']} | Время: {ev['start_time']}-{ev['end_time']} | Название: {ev['title']}"
                )

        if not results:
            return f"Событий по запросу {query!r} не найдено. Попробуйте указать дату (например, '2026-10-08') или тему."

        return "Найденные события:\n" + "\n".join(results)

    def get_event_details(self, event_id: str) -> str:
        """
        Возвращает детальную информацию о событии в формате JSON-строки по его ID.
        """
        eid = event_id.strip()
        for ev in self.events:
            if ev["id"] == eid:
                return json.dumps(ev, ensure_ascii=False, indent=2)

        return f"Событие с ID {event_id!r} не найдено. Сначала выполните поиск событий, чтобы получить корректный ID."

    def _save_to_file(self):
        """Вспомогательный метод для записи текущего состояния в JSON."""
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.events, f, ensure_ascii=False, indent=2)

    def add_event(self, date: str, start_time: str, end_time: str, title: str) -> str:
        """Добавляет событие, проверяет накладки и сохраняет в файл."""

        for ev in self.events:
            if ev["date"] == date:
                if not (end_time <= ev["start_time"] or start_time >= ev[
                    "end_time"]):
                    return f"Ошибка: накладка с событием {ev['title']} ({ev['start_time']}-{ev['end_time']})"

        new_id_num = 1
        if self.events:
            # Пытаемся извлечь число из формата 'ev-01'
            ids = [int(ev['id'].split('-')[1]) for ev in self.events if
                   '-' in ev['id']]
            if ids:
                new_id_num = max(ids) + 1

        new_event = {
            "id": f"ev-{new_id_num:02d}",
            "date": date,
            "start_time": start_time,
            "end_time": end_time,
            "title": title,
            "description": "",
            "tags": []
        }

        self.events.append(new_event)
        self._save_to_file()

        return f"Событие '{title}' успешно добавлено (ID: {new_event['id']})."

    def delete_event(self, event_id: str) -> str:
        """
        Удаляет событие по его ID (например, 'ev-01').
        Используйте, когда пользователь просит отменить или удалить встречу/задачу.
        """
        eid = event_id.strip()
        for i, ev in enumerate(self.events):
            if ev["id"] == eid:
                deleted_title = ev["title"]
                self.events.pop(i)
                self._save_to_file()
                return f"Успех: Событие '{deleted_title}' (ID: {eid}) успешно удалено."

        return f"Ошибка: Событие с ID {event_id!r} не найдено для удаления."

    def update_event_details(self, event_id: str, title: str = None,
                             description: str = None, tags: list = None) -> str:
        """
        Изменяет метаданные события (название, описание, теги) по его ID.
        Не меняет время и дату (для изменения времени используйте метод reschedule_event).
        Параметры, которые менять не нужно, оставляйте None.
        """
        eid = event_id.strip()
        for ev in self.events:
            if ev["id"] == eid:
                if title is not None:
                    ev["title"] = title.strip()
                if description is not None:
                    ev["description"] = description.strip()
                if tags is not None:
                    ev["tags"] = [t.strip() for t in tags]

                self._save_to_file()
                return f"Успех: Метаданные события {eid} успешно обновлены."

        return f"Ошибка: Событие с ID {event_id!r} не найдено."

    def reschedule_event(self, event_id: str, new_date: str = None,
                         new_start_time: str = None,
                         new_end_time: str = None) -> str:
        """
        Переносит событие на другое время или дату по его ID.
        Проверяет накладки с другими событиями на целевую дату.
        """
        eid = event_id.strip()
        target_ev = None

        for ev in self.events:
            if ev["id"] == eid:
                target_ev = ev
                break

        if not target_ev:
            return f"Ошибка: Событие с ID {event_id!r} не найдено."

        # Определяем итоговые параметры для проверки
        date = new_date if new_date else target_ev["date"]
        start_time = new_start_time if new_start_time else target_ev[
            "start_time"]
        end_time = new_end_time if new_end_time else target_ev["end_time"]

        # Валидация пересечений (исключая само переносимое событие)
        for ev in self.events:
            if ev["id"] != eid and ev["date"] == date:
                if not (end_time <= ev["start_time"] or start_time >= ev[
                    "end_time"]):
                    return f"Ошибка переноса: накладка с существующим событием '{ev['title']}' ({ev['start_time']}-{ev['end_time']})"

        # Применяем изменения
        target_ev["date"] = date
        target_ev["start_time"] = start_time
        target_ev["end_time"] = end_time

        self._save_to_file()
        return f"Успех: Событие {eid} успешно перенесено на {date} ({start_time}-{end_time})."

    def get_free_slots(self, date: str, working_start: str = "08:00",
                       working_end: str = "19:00") -> str:
        """
        Показывает свободные временные окна (слоты) на указанную дату в рамках рабочего дня.
        Формат даты: 'YYYY-MM-DD'. Формат времени: 'HH:MM'.
        Используйте перед предложением времени, чтобы агент знал, когда пользователь свободен.
        """
        # Фильтруем и сортируем события на выбранный день
        day_events = [ev for ev in self.events if ev["date"] == date]
        day_events.sort(key=lambda x: x["start_time"])

        if not day_events:
            return f"На {date} весь день свободен с {working_start} до {working_end}."

        free_slots = []
        current_time = working_start

        for ev in day_events:
            # Если между текущим временем и началом события есть окно
            if current_time < ev["start_time"]:
                # Если окно больше или равно рабочему времени (запас на случай, если событие вне рамок)
                if ev[
                    "start_time"] > working_start and current_time < working_end:
                    start_slot = max(current_time, working_start)
                    end_slot = min(ev["start_time"], working_end)
                    if start_slot < end_slot:
                        free_slots.append(f"{start_slot}-{end_slot}")

            # Двигаем указатель времени на конец текущего события
            if ev["end_time"] > current_time:
                current_time = ev["end_time"]

        # Проверяем остаток дня после последнего события
        if current_time < working_end:
            free_slots.append(f"{current_time}-{working_end}")

        if not free_slots:
            return f"На {date} нет свободных окон в рабочее время с {working_start} до {working_end}."

        return f"Свободные окна на {date}:\n" + "\n".join(
            [f"- Свободно: {slot}" for slot in free_slots])