"""add users.token_version for server-side token revocation

Adds the session generation counter every access token is checked against.  A
single ``UPDATE users SET token_version = token_version + 1`` revokes every
outstanding JWT for that account, which is what ``POST /auth/logout`` and the
``/auth/refresh`` absolute-session limit rely on.

The column is ``NOT NULL`` with a server default of ``1`` so the migration is
safe on a non-empty table: existing rows get the same generation their
already-issued tokens are expected to carry.

Portable across SQLite and PostgreSQL:
``op.add_column`` with a literal ``server_default`` is plain
``ALTER TABLE ... ADD COLUMN`` on both, and ``op.drop_column`` maps to
``ALTER TABLE ... DROP COLUMN`` (SQLite 3.35+, Alembic 1.12+).  A batch rebuild
is deliberately avoided: ``users`` carries the functional unique index
``users_email_lower_key`` on ``lower(email)``, which a reflection-based table
recreate cannot reproduce.

Revision ID: c3f7a1d9b2e4
Revises: f7c1a9b3d6e2
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "c3f7a1d9b2e4"
down_revision = "f7c1a9b3d6e2"
branch_labels = None
depends_on = None

_COLUMN = "token_version"


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column(_COLUMN, sa.Integer(), nullable=False, server_default="1"),
    )


def downgrade() -> None:
    op.drop_column("users", _COLUMN)
