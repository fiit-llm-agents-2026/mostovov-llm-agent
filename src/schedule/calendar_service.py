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