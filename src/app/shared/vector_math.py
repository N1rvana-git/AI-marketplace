"""Dialect helpers for vector retrieval.

pgvector only exists on PostgreSQL.  SQLite (local dev, the chaos suite) still
has to exercise the *same* recall semantics, so the cosine similarity is
computed in Python there.  Keeping this in one tiny module prevents the item and
knowledge repositories from drifting apart.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def supports_pgvector(session: Any) -> bool:
    bind = getattr(session, "bind", None)
    return bind is not None and bind.dialect.name == "postgresql"


def cosine_similarity(left: Sequence[float], right: Sequence[float] | None) -> float | None:
    """Cosine similarity in ``[-1, 1]``; ``None`` when the vectors are unusable."""

    if right is None:
        return None
    a = [float(value) for value in left]
    b = [float(value) for value in right]
    if not a or len(a) != len(b):
        return None
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm <= 1e-12:
        return None
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm


__all__ = ["cosine_similarity", "supports_pgvector"]
