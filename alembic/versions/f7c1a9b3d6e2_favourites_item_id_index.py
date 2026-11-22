"""index favourites by item

The ``favourites`` association table has a composite primary key
``(user_id, item_id)``.  A btree on that pair serves "which items did this user
favourite", but not the reverse lookup the application actually performs:
per-listing favourite totals for the dashboard and for list serialisation, and
the item-scoped toggle, all filter on ``item_id`` alone.  Without this index
those become sequential scans of the whole association table.

Both SQLite and PostgreSQL support a plain btree index, so a portable
``create_index``/``drop_index`` pair is enough.

Revision ID: f7c1a9b3d6e2
Revises: e5c8f3b2a1d9
"""

from __future__ import annotations

from alembic import op

revision = "f7c1a9b3d6e2"
down_revision = "e5c8f3b2a1d9"
branch_labels = None
depends_on = None

_INDEX_NAME = "ix_favourites_item_id"


def upgrade() -> None:
    op.create_index(_INDEX_NAME, "favourites", ["item_id"], unique=False)


def downgrade() -> None:
    op.drop_index(_INDEX_NAME, table_name="favourites")
