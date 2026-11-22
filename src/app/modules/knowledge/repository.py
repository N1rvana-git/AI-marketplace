"""Knowledge-base persistence."""

from __future__ import annotations

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.app.core.logging import get_logger, log_extra
from src.app.modules.knowledge.models import KnowledgeModel
from src.app.shared.hybrid_rrf import HybridHit, fuse_ranked
from src.app.shared.vector_math import cosine_similarity, supports_pgvector

logger = get_logger(__name__)

#: Mirrors ``Settings.POLICY_MIN_SIMILARITY``.
DEFAULT_MIN_SIMILARITY = 0.35


async def search_lexical(
    session: AsyncSession, query: str, *, limit: int = 3
) -> list[KnowledgeModel]:
    pattern = f"%{query.strip()}%"
    stmt = (
        select(KnowledgeModel)
        .where(or_(KnowledgeModel.title.ilike(pattern), KnowledgeModel.content.ilike(pattern)))
        .order_by(KnowledgeModel.id)
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars().all())


async def search_by_embedding(
    session: AsyncSession,
    vector: list[float],
    *,
    limit: int = 3,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> list[tuple[KnowledgeModel, float]]:
    """Cosine recall with a noise floor; PostgreSQL uses pgvector, else Python."""

    if supports_pgvector(session):
        distance = KnowledgeModel.embedding.cosine_distance(vector)
        stmt = (
            select(KnowledgeModel, distance.label("distance"))
            .where(
                KnowledgeModel.embedding.is_not(None),
                distance <= 1.0 - min_similarity,
            )
            .order_by(distance, KnowledgeModel.id)
            .limit(limit)
        )
        rows = (await session.execute(stmt)).all()
        return [(row[0], float(1.0 - row[1])) for row in rows]

    stmt = (
        select(KnowledgeModel)
        .where(KnowledgeModel.embedding.is_not(None))
        .order_by(KnowledgeModel.id)
        .limit(max(limit * 20, 200))
    )
    candidates = list((await session.execute(stmt)).scalars().all())
    scored: list[tuple[KnowledgeModel, float]] = []
    for doc in candidates:
        score = cosine_similarity(vector, doc.embedding)
        if score is not None and score >= min_similarity:
            scored.append((doc, score))
    scored.sort(key=lambda pair: (-pair[1], pair[0].id))
    return scored[:limit]


async def list_all(session: AsyncSession, *, limit: int = 100) -> list[KnowledgeModel]:
    return list((await session.execute(select(KnowledgeModel).limit(limit))).scalars().all())


async def hybrid_search(
    session: AsyncSession,
    query: str,
    *,
    vector: list[float] | None = None,
    limit: int = 3,
    pool_size: int = 10,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> list[HybridHit[KnowledgeModel]]:
    cleaned = query.strip()
    if not cleaned:
        return []

    candidate_pool = max(limit * 4, 20, pool_size)
    semantic_docs: list[KnowledgeModel] = []
    top_semantic_sim = 0.0
    if vector is not None:
        semantic_rows = await search_by_embedding(
            session, vector, limit=candidate_pool, min_similarity=min_similarity
        )
        semantic_docs = [doc for doc, _score in semantic_rows]
        if semantic_rows:
            top_semantic_sim = max(score for _doc, score in semantic_rows)

    lexical_docs = await search_lexical(session, cleaned, limit=candidate_pool)
    fused = fuse_ranked(semantic_docs, lexical_docs, key=lambda doc: doc.id)
    hits = fused[:limit]
    logger.info(
        "policy hybrid retrieval",
        extra=log_extra(
            event="policy_hybrid_search",
            mode="hybrid" if vector is not None else "lexical",
            semantic_candidates=len(semantic_docs),
            lexical_candidates=len(lexical_docs),
            top_semantic_sim=round(top_semantic_sim, 4),
            min_similarity=min_similarity,
            candidate_pool=candidate_pool,
            hits=len(hits),
        ),
    )
    return hits


async def create(session: AsyncSession, doc: KnowledgeModel) -> KnowledgeModel:
    session.add(doc)
    await session.commit()
    await session.refresh(doc)
    return doc


__all__ = ["create", "hybrid_search", "list_all", "search_by_embedding", "search_lexical"]
