"""Enable the pgvector extension before any VECTOR column is created.

The very first schema revision (``c924f1debfb5``) declares ``VECTOR(1024)`` /
``VECTOR(512)`` columns, but nothing ever ran ``CREATE EXTENSION vector``.  A
container image shipping the ``pgvector`` library is not enough: the extension
must be created *inside the database*.  On a fresh PostgreSQL database the old
chain therefore failed immediately::

    sqlalchemy.exc.ProgrammingError: type "vector" does not exist
    [SQL: CREATE TABLE knowledge_base (... embedding VECTOR(1024) ...)]

which made the compose ``migrate`` service exit 1 and blocked the whole stack.
This revision is the new chain base, so a clean ``alembic upgrade head`` (CI,
Docker compose, Kubernetes Job) always enables the extension first.

SQLite has no pgvector; the app degrades to lexical search there, so the
migration is a deliberate no-op on every non-PostgreSQL dialect.

Revision ID: a8d3e6f1c204
Revises: (none - this is the new base)
Create Date: 2026-11-21
"""

from __future__ import annotations

from alembic import op

revision: str = "a8d3e6f1c204"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    # Idempotent: safe when a DBA already provisioned the extension. Requires a
    # role allowed to install extensions (the compose superuser satisfies this).
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    # Deliberately a no-op: the extension is shared infrastructure and dropping
    # it would destroy vector columns/indexes still in use.
    return
