"""Persist active Telegram conversations.

Revision ID: 0002_telegram_sessions
Revises: 0001_schedule_tables
"""
from alembic import op
import sqlalchemy as sa

revision = "0002_telegram_sessions"
down_revision = "0001_schedule_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "telegram_sessions",
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column("telegram_chat_id", sa.BigInteger(), nullable=False),
        sa.Column("thread_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("telegram_user_id", "telegram_chat_id"),
        sa.UniqueConstraint("thread_id"),
    )


def downgrade() -> None:
    op.drop_table("telegram_sessions")
