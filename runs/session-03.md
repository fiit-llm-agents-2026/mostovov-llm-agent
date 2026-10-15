Инструмент: calendar_search_schedule
{
  "type": "function",
  "function": {
    "name": "calendar_search_schedule",
    "description": "Ищет события в расписании по ключевому слову, дате (формат ГГГГ-ММ-ДД)\nили названию (например, '2026-10-08' или 'Unix').\nВозвращает список ID и краткую информацию о событиях.",
    "parameters": {
      "properties": {
        "query": {
          "type": "string"
        }
      },
      "required": [
        "query"
      ],
      "type": "object"
    }
  }
}

Инструмент: calendar_get_event_details
{
  "type": "function",
  "function": {
    "name": "calendar_get_event_details",
    "description": "Возвращает детальную информацию о событии (время начала/окончания,\nописание и теги) по строгому ID события, полученному из инструмента search_schedule.",
    "parameters": {
      "properties": {
        "event_id": {
          "type": "string"
        }
      },
      "required": [
        "event_id"
      ],
      "type": "object"
    }
  }
}

Инструмент: calendar_add_event
{
  "type": "function",
  "function": {
    "name": "calendar_add_event",
    "description": "Создает новую запись в календаре.",
    "parameters": {
      "properties": {
        "date": {
          "description": "Дата в формате ГГГГ-ММ-ДД.",
          "type": "string"
        },
        "start_time": {
          "description": "Время начала ЧЧ:ММ.",
          "type": "string"
        },
        "end_time": {
          "description": "Время окончания ЧЧ:ММ.",
          "type": "string"
        },
        "title": {
          "description": "Название события.",
          "type": "string"
        }
      },
      "required": [
        "date",
        "start_time",
        "end_time",
        "title"
      ],
      "type": "object"
    }
  }
}

Инструмент: task_create
{
  "type": "function",
  "function": {
    "name": "task_create",
    "description": "Создает задачу в списке дел.",
    "parameters": {
      "properties": {
        "title": {
          "description": "Название задачи.",
          "type": "string"
        },
        "description": {
          "description": "Описание задачи.",
          "type": "string"
        },
        "deadline": {
          "description": "Дедлайн в формате ГГГГ-ММ-ДД.",
          "type": "string"
        },
        "parent_id": {
          "default": null,
          "description": "ID родительской задачи, если есть.",
          "type": "string"
        }
      },
      "required": [
        "title",
        "description",
        "deadline"
      ],
      "type": "object"
    }
  }
}

Инструмент: task_list
{
  "type": "function",
  "function": {
    "name": "task_list",
    "description": "Возвращает список всех текущих задач.",
    "parameters": {
      "properties": {},
      "type": "object"
    }
  }
}






Вопрос пользователя: Мне поставили пару на 2026-10-07 на 12:50 полтора часа - запиши её в календарь, также на эту пару задали домашнее задание - настроить среду компьютера. Запиши это в мои задачи, дедлайн поставь время начала пары.

Langfuse активирован

[Middleware: Tool call] Tool: calendar_add_event, Args: {'date': '2026-10-07', 'start_time': '12:50', 'end_time': '14:20', 'title': 'Пара'}
[Middleware: Tool call] Tool: task_create, Args: {'title': 'Настроить среду компьютера', 'description': 'Домашнее задание к паре 2026-10-07 12:50: настроить среду компьютера.', 'deadline': '2026-10-07'}
[Middleware: Tool call] Tool: calendar_search_schedule, Args: {'query': '2026-10-07'}
================================ Human Message =================================

Мне поставили пару на 2026-10-07 на 12:50 полтора часа - запиши её в календарь, также на эту пару задали домашнее задание - настроить среду компьютера. Запиши это в мои задачи, дедлайн поставь время начала пары.
================================== Ai Message ==================================

I'll add the class to your calendar and create the homework task.
Tool Calls:
  calendar_add_event (call_c39ddb3894ac42d6aca8bfdd)
 Call ID: call_c39ddb3894ac42d6aca8bfdd
  Args:
    date: 2026-10-07
    start_time: 12:50
    end_time: 14:20
    title: Пара
  task_create (call_d1fddf9a159b488d96c4c4e5)
 Call ID: call_d1fddf9a159b488d96c4c4e5
  Args:
    title: Настроить среду компьютера
    description: Домашнее задание к паре 2026-10-07 12:50: настроить среду компьютера.
    deadline: 2026-10-07
================================= Tool Message =================================
Name: calendar_add_event

Ошибка: накладка с событием Пара (12:50-14:20)
================================= Tool Message =================================
Name: task_create

Задача Настроить среду компьютера создана (ID: task-1).
================================== Ai Message ==================================

Вот что получилось:

✅ **Задача создана:** «Настроить среду компьютера» (ID: task-1), дедлайн — 2026-10-07 (время начала пары).

⚠️ **С календарём проблема:** при попытке записать пару на 2026-10-07, 12:50–14:20 система вернула ошибку накладки — на это время уже стоит другое событие «Пара» с теми же часами.

Скорее всего, запись уже существует (возможно, вы её создавали ранее). Давайте проверю, что там за событие:
Tool Calls:
  calendar_search_schedule (call_634d84070e8e4ea5b90b3605)
 Call ID: call_634d84070e8e4ea5b90b3605
  Args:
    query: 2026-10-07
================================= Tool Message =================================
Name: calendar_search_schedule

Найденные события:
ID: ev-06 | Дата: 2026-10-07 | Время: 12:50-14:20 | Название: Пара
================================== Ai Message ==================================

Разобрался — запись на 2026-10-07 уже существует:

📅 **ev-06** — «Пара», 2026-10-07, 12:50–14:20 — полтора часа ровно то, что нужно.

То есть событие в календаре уже было, поэтому дубликат не создался. Всё на месте:

- ✅ Пара в календаре: **2026-10-07, 12:50–14:20** (ev-06)
- ✅ Задача: **«Настроить среду компьютера»** (task-1), дедлайн 2026-10-07

Если хотите, могу переименовать пару (например, на название предмета) или скорректировать время.



### Токены:
![img_1.png](img_1.png)

Первый запрос был самым дорогим 800токенов -> 210. Для последующих данные брались из кеша и токены экономились. А в первом запросе есть сам вопрос + промпт + описание схем тулов, что съедает токены.

| Вызов | Input Cache | Input New | Output |
| :--- | :--- | :--- | :--- |
| **Call 1** | 0 | 840 | 210 |
| **Call 2** | 768 | 339 | 186 |
| **Call 3** | 1024 | 320 | 177 |
| **ИТОГО** | **1792** | **1499** | **573** |

для дипсика
>  $(1499/10^6 \times 10.68) + (573/10^6 \times 21.36) = 0.0282$ руб.

