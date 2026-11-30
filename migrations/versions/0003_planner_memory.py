"""Add per-user Memento case memory and resumable planner runs.

Revision ID: 0003_planner_memory
Revises: 0002_telegram_sessions
"""
from alembic import op
import sqlalchemy as sa

revision = "0003_planner_memory"
down_revision = "0002_telegram_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "planner_cases",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("thread_id", sa.String(length=200), nullable=False),
        sa.Column("task_text", sa.Text(), nullable=False),
        sa.Column("plan", sa.JSON(), nullable=False),
        sa.Column("outcome", sa.Text(), nullable=False),
        sa.Column("reward", sa.Integer(), nullable=True),
        sa.Column("evidence", sa.String(length=40), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_activity", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_planner_cases_user_id", "planner_cases", ["user_id"])
    op.create_table(
        "planner_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("thread_id", sa.String(length=200), nullable=False),
        sa.Column("state", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "thread_id", name="uq_planner_user_thread"),
    )


def downgrade() -> None:
    op.drop_table("planner_runs")
    op.drop_index("ix_planner_cases_user_id", table_name="planner_cases")
    op.drop_table("planner_cases")
