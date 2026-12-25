"""Item persistence.

All writes go through explicit statements so the concurrency-sensitive ones
(stock decrement) are a single atomic ``UPDATE ... WHERE inventory >= :qty`` -
correct on PostgreSQL *and* SQLite, unlike ``SELECT ... FOR UPDATE`` which SQLite
silently ignores.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.app.core.logging import get_logger, log_extra
from src.app.modules.items.models import ItemModel, TagModel, favourites
from src.app.shared.hybrid_rrf import HybridHit, fuse_ranked
from src.app.shared.vector_math import cosine_similarity, supports_pgvector

logger = get_logger(__name__)

#: Mirrors ``Settings.EMBEDDING_MIN_SIMILARITY``; callers pass the configured
#: value explicitly, the default keeps direct/unit calls sensible.
DEFAULT_MIN_SIMILARITY = 0.35


async def list_items(
    session: AsyncSession,
    *,
    skip: int,
    limit: int,
    search: str | None = None,
    is_offer: bool | None = None,
    owner_id: int | None = None,
    tag_id: int | None = None,
    in_stock_only: bool = False,
) -> tuple[list[ItemModel], int]:
    filters = []
    if is_offer is not None:
        filters.append(ItemModel.is_offer == is_offer)
    if search:
        pattern = f"%{search.strip()}%"
        filters.append(or_(ItemModel.name.ilike(pattern), ItemModel.image_path.ilike(pattern)))
    if owner_id is not None:
        filters.append(ItemModel.owner_id == owner_id)
    if tag_id is not None:
        # Exact tag membership, independent of the listing name.  Filtering on
        # ``search=<tag name>`` misses tagged listings whose name does not
        # contain the tag text.
        filters.append(ItemModel.tags.any(TagModel.id == tag_id))
    if in_stock_only:
        filters.append(ItemModel.inventory > 0)

    total = int(
        await session.scalar(select(func.count()).select_from(ItemModel).where(*filters)) or 0
    )
    stmt = select(ItemModel).where(*filters).order_by(ItemModel.id.desc()).offset(skip).limit(limit)
    items = list((await session.execute(stmt)).scalars().all())
    return items, total


async def get_by_id(session: AsyncSession, item_id: int) -> ItemModel | None:
    # ``tags`` are needed to render a listing; ``favourited_by`` is not (totals
    # come from ``favourite_counts``), so it is intentionally not eager-loaded.
    stmt = select(ItemModel).options(selectinload(ItemModel.tags)).where(ItemModel.id == item_id)
    return (await session.execute(stmt)).scalars().first()


async def list_for_owner(
    session: AsyncSession, owner_id: int, *, limit: int = 200
) -> list[ItemModel]:
    """Newest listings of one owner, hard-capped for the dashboard.

    The dashboard aggregates favourite counts for every returned row, so an
    unbounded list would let a large seller materialise the whole catalogue in
    memory on a single request (O(items) rows + O(items) IN() parameters).
    """

    stmt = (
        select(ItemModel)
        .where(ItemModel.owner_id == owner_id)
        .order_by(ItemModel.id.desc())
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars().all())


async def create(session: AsyncSession, item: ItemModel) -> ItemModel:
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return item


async def delete_item(session: AsyncSession, item: ItemModel) -> None:
    await session.delete(item)
    await session.commit()


async def update_fields(
    session: AsyncSession, item: ItemModel, values: dict[str, object]
) -> ItemModel:
    for key, value in values.items():
        setattr(item, key, value)
    await session.commit()
    await session.refresh(item)
    return item


async def decrement_stock(session: AsyncSession, item_id: int, quantity: int = 1) -> bool:
    """Atomically reserve stock. Returns False when there is not enough left."""

    statement = (
        update(ItemModel)
        .where(ItemModel.id == item_id, ItemModel.inventory >= quantity)
        .values(
            inventory=ItemModel.inventory - quantity,
            # PostgreSQL/SQLite evaluate the right-hand side against the old row,
            # so this is "new inventory == 0".
            is_sold=(ItemModel.inventory - quantity) <= 0,
        )
        .execution_options(synchronize_session=False)
    )
    result = await session.execute(statement)
    # SQLAlchemy 2.1 no longer types rowcount on Result; DML still returns CursorResult.
    return bool(cast(Any, result).rowcount == 1)


async def set_embedding(session: AsyncSession, item_id: int, vector: list[float]) -> bool:
    result = await session.execute(
        update(ItemModel)
        .where(ItemModel.id == item_id)
        .values(embedding=vector)
        .execution_options(synchronize_session=False)
    )
    await session.commit()
    # SQLAlchemy 2.1 no longer types rowcount on Result; DML still returns CursorResult.
    return bool(cast(Any, result).rowcount == 1)


async def search_by_text_embedding(
    session: AsyncSession,
    vector: list[float],
    *,
    limit: int = 5,
    keyword: str | None = None,  # accepted for compatibility; deliberately ignored
    category: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    include_wants: bool = False,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> list[tuple[ItemModel, float]]:
    """Cosine semantic recall over **structured filters only**.

    ``keyword`` is accepted for backwards compatibility but has no effect: the
    semantic leg must never require a natural-language query to appear literally
    in a listing name.  Doing so was the ``mode=hybrid, hits=0`` production bug -
    a true 0.4916 similarity was discarded by
    ``name ILIKE '%打 CS2 用的高刷屏幕%'``.

    PostgreSQL uses pgvector ``<=>``; other dialects (SQLite dev/tests) compute
    the same cosine similarity in Python so behaviour is identical.
    """

    filters = _structured_filters(
        category,
        min_price,
        max_price,
        include_wants=include_wants,
    )
    if supports_pgvector(session):
        distance = ItemModel.embedding.cosine_distance(vector)
        stmt = (
            select(ItemModel, distance.label("distance"))
            .where(
                *filters,
                ItemModel.embedding.is_not(None),
                # ``min_similarity`` is a cosine floor: distance = 1 - similarity.
                distance <= 1.0 - min_similarity,
            )
            .order_by(distance, ItemModel.id)
            .limit(limit)
        )
        rows = (await session.execute(stmt)).all()
        return [(row[0], float(1.0 - row[1])) for row in rows]

    # Portable fallback (SQLite dev/test): same cosine maths, no pgvector.
    stmt = (
        select(ItemModel)
        .where(*filters, ItemModel.embedding.is_not(None))
        .order_by(ItemModel.id)
        .limit(max(limit * 20, 500))
    )
    candidates = list((await session.execute(stmt)).scalars().all())
    scored: list[tuple[ItemModel, float]] = []
    for item in candidates:
        score = cosine_similarity(vector, item.embedding)
        if score is not None and score >= min_similarity:
            scored.append((item, score))
    scored.sort(key=lambda pair: (-pair[1], pair[0].id))
    return scored[:limit]


def _structured_filters(
    category: str | None,
    min_price: float | None,
    max_price: float | None,
    *,
    include_wants: bool = False,
) -> list[Any]:
    """Hard filters shared by both retrieval legs (no free-text matching)."""

    # ``inventory > 0`` keeps sold-out listings out; ``is_offer`` defaults to
    # sale posts only because the assistant searches for something to buy.
    filters: list[Any] = [ItemModel.inventory > 0]
    if not include_wants:
        filters.append(ItemModel.is_offer.is_(True))
    if category:
        pattern = f"%{category.strip()}%"
        filters.append(ItemModel.tags.any(TagModel.name.ilike(pattern)))
    if min_price is not None:
        filters.append(ItemModel.price >= min_price)
    if max_price is not None:
        filters.append(ItemModel.price <= max_price)
    return filters


def _item_filters(
    keyword: str | None,
    category: str | None,
    min_price: float | None,
    max_price: float | None,
    *,
    include_wants: bool = False,
) -> list[Any]:
    """Lexical-leg filters: structured filters **plus** the explicit keyword."""

    filters = _structured_filters(
        category,
        min_price,
        max_price,
        include_wants=include_wants,
    )
    if keyword:
        pattern = f"%{keyword.strip()}%"
        filters.append(or_(ItemModel.name.ilike(pattern), ItemModel.image_path.ilike(pattern)))
    return filters


async def search_lexical_hybrid(
    session: AsyncSession,
    *,
    keyword: str | None,
    category: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    sort_by: str = "relevance",
    include_wants: bool = False,
    limit: int = 10,
) -> list[ItemModel]:
    """Keyword + structured filter leg of hybrid retrieval."""

    stmt = select(ItemModel).where(
        *_item_filters(
            keyword,
            category,
            min_price,
            max_price,
            include_wants=include_wants,
        )
    )
    if sort_by == "price_asc":
        stmt = stmt.order_by(ItemModel.price.asc(), ItemModel.id.desc())
    elif sort_by == "price_desc":
        stmt = stmt.order_by(ItemModel.price.desc(), ItemModel.id.desc())
    elif sort_by == "newest":
        stmt = stmt.order_by(ItemModel.id.desc())
    else:
        stmt = stmt.order_by(ItemModel.id.desc())
    stmt = stmt.limit(limit)
    return list((await session.execute(stmt)).scalars().all())


async def hybrid_search(
    session: AsyncSession,
    *,
    keyword: str | None,
    vector: list[float] | None = None,
    category: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    sort_by: str = "relevance",
    include_wants: bool = False,
    limit: int = 5,
    pool_size: int = 15,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> list[HybridHit[ItemModel]]:
    """Run semantic + lexical retrieval and fuse them with RRF.

    ``candidate_pool`` is the per-retriever depth; it must be comfortably wider
    than ``limit`` so the fusion has enough material to rerank without dropping
    a legitimately relevant vector hit.

    ``keyword`` belongs to the **lexical** leg only.  Forwarding it to the
    semantic leg is the production bug that produced ``mode=hybrid, hits=0``
    for a true 0.4916 cosine hit.
    """

    candidate_pool = max(limit * 4, 20, pool_size)
    semantic_items: list[ItemModel] = []
    top_semantic_sim = 0.0
    if vector is not None:
        semantic_rows = await search_by_text_embedding(
            session,
            vector,
            limit=candidate_pool,
            category=category,
            min_price=min_price,
            max_price=max_price,
            include_wants=include_wants,
            min_similarity=min_similarity,
        )
        semantic_items = [item for item, _score in semantic_rows]
        if semantic_rows:
            top_semantic_sim = max(score for _item, score in semantic_rows)

    lexical_items = await search_lexical_hybrid(
        session,
        keyword=keyword,
        category=category,
        min_price=min_price,
        max_price=max_price,
        sort_by=sort_by,
        include_wants=include_wants,
        limit=candidate_pool,
    )
    fused = fuse_ranked(semantic_items, lexical_items, key=lambda item: item.id)
    hits = fused[:limit]

    # One structured line is enough to attribute a bad recall in seconds:
    # mode / candidate counts / best similarity / the applied noise floor.
    logger.info(
        "hybrid retrieval",
        extra=log_extra(
            event="hybrid_search",
            mode="hybrid" if vector is not None else "lexical",
            semantic_candidates=len(semantic_items),
            lexical_candidates=len(lexical_items),
            top_semantic_sim=round(top_semantic_sim, 4),
            min_similarity=min_similarity,
            candidate_pool=candidate_pool,
            hits=len(hits),
        ),
    )
    if vector is not None and not semantic_items:
        logger.info(
            "semantic leg had a query vector but no candidate passed its filters",
            extra=log_extra(
                event="hybrid_semantic_empty",
                min_similarity=min_similarity,
                lexical_candidates=len(lexical_items),
            ),
        )
    return hits


async def list_with_image_embedding(session: AsyncSession) -> list[ItemModel]:
    stmt = select(ItemModel).where(ItemModel.image_embedding.is_not(None)).order_by(ItemModel.id)
    return list((await session.execute(stmt)).scalars().all())


# --------------------------------------------------------------------------- #
# Tags
# --------------------------------------------------------------------------- #
#: Upper bound for the public tag list.  The tag table is user-writable, so an
#: uncapped ``SELECT *`` grows with every created tag and would eventually ship
#: the whole table to every anonymous visitor.
TAG_LIST_LIMIT = 200


async def list_tags(session: AsyncSession, *, limit: int = TAG_LIST_LIMIT) -> list[TagModel]:
    stmt = select(TagModel).order_by(TagModel.id).limit(limit)
    return list((await session.execute(stmt)).scalars().all())


async def get_tag_by_name(session: AsyncSession, name: str) -> TagModel | None:
    stmt = select(TagModel).where(func.lower(TagModel.name) == name.strip().lower())
    return (await session.execute(stmt)).scalars().first()


async def get_tag_by_id(session: AsyncSession, tag_id: int) -> TagModel | None:
    return await session.get(TagModel, tag_id)


async def get_tags_by_ids(session: AsyncSession, tag_ids: list[int]) -> list[TagModel]:
    if not tag_ids:
        return []
    unique_ids = sorted({int(tag_id) for tag_id in tag_ids})
    stmt = select(TagModel).where(TagModel.id.in_(unique_ids))
    return list((await session.execute(stmt)).scalars().all())


async def create_tag(session: AsyncSession, name: str) -> TagModel:
    tag = TagModel(name=name.strip())
    session.add(tag)
    await session.commit()
    await session.refresh(tag)
    return tag


async def delete_tag(session: AsyncSession, tag: TagModel) -> None:
    from src.app.modules.items.models import item_tag

    # Delete the association rows with SQL instead of iterating ``tag.items``:
    # that relationship is lazy, and touching it inside async code raises
    # MissingGreenlet.
    await session.execute(delete(item_tag).where(item_tag.c.tag_id == tag.id))
    await session.delete(tag)
    await session.commit()


# --------------------------------------------------------------------------- #
# Favourites
# --------------------------------------------------------------------------- #
async def favourite_counts(session: AsyncSession, item_ids: Sequence[int]) -> dict[int, int]:
    """Public favourite totals for a page of listings, in one aggregate query."""

    if not item_ids:
        return {}
    stmt = (
        select(favourites.c.item_id, func.count())
        .where(favourites.c.item_id.in_(list(item_ids)))
        .group_by(favourites.c.item_id)
    )
    rows = (await session.execute(stmt)).all()
    return {int(item_id): int(count) for item_id, count in rows}


async def favourited_item_ids(
    session: AsyncSession, *, user_id: int, item_ids: Sequence[int]
) -> set[int]:
    """Subset of ``item_ids`` the given user has favourited (one query)."""

    if not item_ids:
        return set()
    stmt = select(favourites.c.item_id).where(
        favourites.c.user_id == user_id,
        favourites.c.item_id.in_(list(item_ids)),
    )
    return {int(item_id) for item_id in (await session.execute(stmt)).scalars()}


async def toggle_favourite(session: AsyncSession, item: ItemModel, user_id: int) -> bool:
    """Return True when the item is now favourited, False when removed.

    The membership check is a primary-key lookup against the association table
    instead of materialising ``item.favourited_by`` (which is ``noload`` now and
    would silently look empty).
    """

    existing = await session.scalar(
        select(favourites.c.user_id)
        .where(favourites.c.user_id == user_id, favourites.c.item_id == item.id)
        .limit(1)
    )
    if existing is not None:
        await session.execute(
            delete(favourites).where(
                favourites.c.user_id == user_id,
                favourites.c.item_id == item.id,
            )
        )
        await session.commit()
        return False
    await session.execute(favourites.insert().values(user_id=user_id, item_id=item.id))
    await session.commit()
    return True


__all__ = [
    "create",
    "create_tag",
    "decrement_stock",
    "delete_item",
    "delete_tag",
    "favourite_counts",
    "favourited_item_ids",
    "get_by_id",
    "get_tag_by_id",
    "get_tag_by_name",
    "get_tags_by_ids",
    "hybrid_search",
    "list_for_owner",
    "list_items",
    "list_tags",
    "list_with_image_embedding",
    "search_by_text_embedding",
    "search_lexical_hybrid",
    "set_embedding",
    "toggle_favourite",
    "update_fields",
]
