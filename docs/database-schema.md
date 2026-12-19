# Database map (Langfuse excluded)

Memento does not have a separate database. Its case bank and pending planner
conversation state are tables in the same application PostgreSQL database as
tasks, calendar events, and Telegram sessions. LangGraph checkpoint data is
stored alongside them when the Docker API or Telegram polling service uses
`PostgresSaver`.

```mermaid
flowchart LR
  TG[Telegram user and chat] -->|user_id, thread_id| TS[(agent-postgres)]
  BOT[Telegram bot] --> TS
  BOT -->|request| MAPI[Memento Planner API]
  MAPI -->|plan and case retrieval| TS
  MAPI -->|subtasks over HTTP| AAPI[Agent API]
  AAPI -->|calendar and task tools| TS
  AAPI -->|LangGraph checkpoints| TS
  MAPI -->|case embeddings via provider| LLM[LLM / embedding provider]
  MAPI -->|case rows and embeddings| TS
  MAIN[src/main.py local mode] -->|schedule data| TS
  MAIN -->|local checkpoint| TICKETS[(tickets.db SQLite)]
  AAPI -->|long-term user memory| MEM[(agent_memory.db SQLite)]
```

```mermaid
erDiagram
  TASKS {
    int id PK
    string user_id
    string title
    text description
    date deadline
    string status
    int parent_id FK
    datetime created_at
  }
  CALENDAR_EVENTS {
    int id PK
    string user_id
    date event_date
    time start_time
    time end_time
    string title
    text description
    json tags
    datetime created_at
  }
  TELEGRAM_SESSIONS {
    bigint telegram_user_id PK
    bigint telegram_chat_id PK
    string thread_id UK
    datetime created_at
    datetime updated_at
  }
  PLANNER_CASES {
    int id PK
    string user_id
    string thread_id
    text task_text
    json plan
    text outcome
    int reward
    string evidence
    json embedding
    datetime created_at
    datetime last_activity
  }
  PLANNER_RUNS {
    int id PK
    string user_id
    string thread_id
    json state
    datetime updated_at
  }
  LANGGRAPH_CHECKPOINTS {
    string thread_id
    string checkpoint_id
    json checkpoint_state
    json metadata
  }

  TASKS o|--o{ TASKS : "parent_id -> id (subtasks)"
  TELEGRAM_SESSIONS }o..o{ PLANNER_RUNS : "logical: thread_id + Telegram user_id"
  PLANNER_RUNS }o..o{ PLANNER_CASES : "logical: same user_id / thread_id"
  TELEGRAM_SESSIONS }o..o{ LANGGRAPH_CHECKPOINTS : "logical: thread_id"
```

## Stores and their contents

| Store | Used by | Contents |
|---|---|---|
| `agent-postgres` | Docker agent, bot, and Memento services | `tasks`, `calendar_events`, `telegram_sessions`, `planner_cases`, `planner_runs`, Alembic migration table, and LangGraph PostgreSQL checkpoint tables |
| `agent_memory.db` (SQLite) | Agent API or local graph | LangGraph Store records for explicitly saved long-term user memories and their search index |
| `tickets.db` (SQLite) | Local `src/main.py` graph when no checkpointer is injected | LangGraph conversation checkpoints for the local demo |
| In-memory SQLite | `tests/agent_scenarios` only | Temporary task and calendar tables, discarded after each test |

The dashed associations in the diagram are application-level keys, not SQL
foreign keys. There is no `users` table: task, calendar, and Memento rows are
scoped by `user_id`. `planner_cases.embedding` is stored as JSON in PostgreSQL;
the planner computes similarity in application code. `planner_runs.state`
holds pending planner state and recent conversation turns. The detailed
columns in `LANGGRAPH_CHECKPOINTS` are conceptual; LangGraph owns the actual
checkpoint table layout and migrations.
