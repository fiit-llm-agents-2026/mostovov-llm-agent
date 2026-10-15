import json


class TaskService:
    def __init__(self, json_path: str):
        self.tasks = []

    def create_task(self, title: str, description: str, deadline: str, parent_id: str = None) -> str:
        tid = f"task-{len(self.tasks) + 1}"
        self.tasks.append(
            {"id": tid, "title": title, "description": description,
             "deadline": deadline, "parent_id": parent_id})
        return f"Задача {title} создана (ID: {tid})."

    def get_tasks(self) -> str:
        return "\n".join(
            [f"ID: {t['id']} | {t['title']} (Дедлайн: {t['deadline']})" for t in self.tasks])