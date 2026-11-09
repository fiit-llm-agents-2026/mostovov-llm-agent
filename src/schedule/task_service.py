import json
import os

class TaskService:
    def __init__(self, json_path: str):
        self.json_path = json_path
        self.tasks = []
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                try:
                    self.tasks = json.load(f)
                except json.JSONDecodeError:
                    self.tasks = []

    def _save_to_file(self):
        """Вспомогательный метод для сохранения изменений в JSON."""
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.tasks, f, ensure_ascii=False, indent=2)

    def create_task(self, title: str, description: str, deadline: str, parent_id: str = None) -> str:
        new_id_num = 1
        if self.tasks:
            ids = [int(t['id'].split('-')[1]) for t in self.tasks if
                   '-' in t['id']]
            if ids:
                new_id_num = max(ids) + 1

        tid = f"task-{new_id_num:02d}"

        new_task = {
            "id": tid,
            "title": title.strip(),
            "description": description.strip(),
            "deadline": deadline.strip(),
            "parent_id": parent_id.strip() if parent_id else None,
            "status": "pending"
        }

        self.tasks.append(new_task)
        self._save_to_file()
        return f"Задача '{title}' создана (ID: {tid})."

    def get_tasks(self, status_filter: str = "all") -> str:
        """Возвращает список задач. Может фильтровать по статусу: 'pending', 'completed', 'all'."""
        filtered = self.tasks
        if status_filter in ["pending", "completed"]:
            filtered = [t for t in self.tasks if t["status"] == status_filter]

        if not filtered:
            return f"Задач со статусом '{status_filter}' не найдено."

        lines = []
        for t in filtered:
            status_mark = "[ ]" if t["status"] == "pending" else "[X]"
            parent_info = f" | Подзадача для {t['parent_id']}" if t[
                "parent_id"] else ""
            lines.append(
                f"{status_mark} ID: {t['id']} | {t['title']} (Дедлайн: {t['deadline']}){parent_info}")

        return "\n".join(lines)

    def complete_task(self, task_id: str) -> str:
        """Отмечает задачу и все её подзадачи как выполненные."""
        tid = task_id.strip()
        target_task = None

        for t in self.tasks:
            if t["id"] == tid:
                target_task = t
                break

        if not target_task:
            return f"Ошибка: Задача с ID '{task_id}' не найдена."

        target_task["status"] = "completed"

        # Автоматически закрываем все дочерние подзадачи
        subtasks_count = 0
        for t in self.tasks:
            if t["parent_id"] == tid and t["status"] != "completed":
                t["status"] = "completed"
                subtasks_count += 1

        self._save_to_file()

        sub_msg = f" и её подзадач ({subtasks_count} шт.)" if subtasks_count > 0 else ""
        return f"Успех: Статус задачи '{target_task['title']}' (ID: {tid}){sub_msg} изменен на 'Выполнено'."

    def update_task(self, task_id: str, title: str = None,
                    description: str = None, deadline: str = None,
                    parent_id: str = None) -> str:
        """Обновляет любые поля задачи по её ID. Передавайте только те поля, которые нужно изменить."""
        tid = task_id.strip()
        for t in self.tasks:
            if t["id"] == tid:
                if title is not None: t["title"] = title.strip()
                if description is not None: t[
                    "description"] = description.strip()
                if deadline is not None: t["deadline"] = deadline.strip()
                if parent_id is not None: t[
                    "parent_id"] = parent_id.strip() if parent_id else None

                self._save_to_file()
                return f"Успех: Задача {tid} успешно обновлена."

        return f"Ошибка: Задача с ID '{task_id}' не найдена."

    def delete_task(self, task_id: str) -> str:
        """Удаляет задачу по её ID. Если у задачи есть подзадачи, они становятся самостоятельными (parent_id зануляется)."""
        tid = task_id.strip()
        for i, t in enumerate(self.tasks):
            if t["id"] == tid:
                deleted_title = t["title"]
                self.tasks.pop(i)

                # Обработка подзадач оставшихся без родителя
                for sub in self.tasks:
                    if sub["parent_id"] == tid:
                        sub["parent_id"] = None

                self._save_to_file()
                return f"Успех: Задача '{deleted_title}' (ID: {tid}) удалена."

        return f"Ошибка: Задача с ID '{task_id}' не найдена для удаления."

    def get_subtasks(self, parent_id: str) -> str:
        """Возвращает дерево подзадач для конкретного parent_id."""
        pid = parent_id.strip()
        subtasks = [t for t in self.tasks if t["parent_id"] == pid]

        if not subtasks:
            return f"У задачи {pid} нет подзадач."

        lines = [f"Подзадачи для {pid}:"]
        for t in subtasks:
            status_mark = "[ ]" if t["status"] == "pending" else "[X]"
            lines.append(
                f"  {status_mark} ID: {t['id']} | {t['title']} (Дедлайн: {t['deadline']})")

        return "\n".join(lines)

    def get_task_by_id(self, task_id: str) -> str:
        """Возвращает детальную информацию о конкретной задаче в формате JSON-строки."""
        tid = task_id.strip()
        for t in self.tasks:
            if t["id"] == tid:
                return json.dumps(t, ensure_ascii=False, indent=2)
        return f"Ошибка: Задача с ID '{task_id}' не найдена."

    def get_tasks_in_date_range(self, start_date: str = None,
                                end_date: str = None) -> str:
        """
        Фильтрует задачи по дедлайну в диапазоне дат от start_date до end_date (включительно).
        Формат дат: 'ГГГГ-ММ-ДД'. Если один из параметров None, то диапазон открыт с этой стороны.
        """
        if not self.tasks:
            return "Список задач пуст."

        filtered = []
        for t in self.tasks:
            deadline_str = t["deadline"].strip()

            # Если у задачи некорректный формат или нет дедлайна, пропускаем при строгой фильтрации
            if not deadline_str:
                continue

            # Посимвольное сравнение строк в формате YYYY-MM-DD работает корректно
            match_start = (start_date is None) or (
                        deadline_str >= start_date.strip())
            match_end = (end_date is None) or (deadline_str <= end_date.strip())

            if match_start and match_end:
                filtered.append(t)

        if not filtered:
            return f"Задач в диапазоне дат с {start_date} по {end_date} не найдено."

        lines = [
            f"Задачи в диапазоне {start_date or '...'} — {end_date or '...'}:"]
        for t in filtered:
            status_mark = "" if t["status"] == "pending" else "[X]"
            lines.append(
                f"  {status_mark} ID: {t['id']} | {t['title']} (Дедлайн: {t['deadline']})")

        return "\n".join(lines)