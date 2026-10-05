import json
import os


class CalendarService:
    def __init__(self, json_path: str):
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