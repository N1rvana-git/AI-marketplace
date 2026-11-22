"""Policy retrieval ("RAG") used by the agent's knowledge tool."""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.app.modules.knowledge import repository
from src.app.modules.knowledge.models import KnowledgeModel
from src.app.shared.embeddings import safe_embed
from src.app.shared.hybrid_rrf import HybridHit


async def embed_query(embeddings: Any, query: str) -> list[float] | None:
    """Compute the policy query vector before any DB session is opened."""

    return await safe_embed(embeddings, query)


async def search_policy_hybrid(
    session: AsyncSession,
    query: str,
    *,
    embeddings: Any | None,
    limit: int = 3,
    query_vector: list[float] | None = None,
    min_similarity: float = repository.DEFAULT_MIN_SIMILARITY,
) -> tuple[list[HybridHit[KnowledgeModel]], str]:
    """Semantic + lexical policy retrieval fused with RRF.

    Any embedding failure degrades to lexical retrieval - a policy question must
    never fail because the embedding provider is down.
    """

    cleaned = query.strip()
    if not cleaned:
        return [], "empty"

    vector = query_vector
    if vector is None:
        vector = await embed_query(embeddings, cleaned)

    hits = await repository.hybrid_search(
        session,
        cleaned,
        vector=vector,
        limit=limit,
        min_similarity=min_similarity,
    )
    return hits, "hybrid" if vector is not None else "lexical"


async def search_policy(
    session: AsyncSession,
    query: str,
    *,
    embeddings: Any | None,
    limit: int = 3,
    query_vector: list[float] | None = None,
    min_similarity: float = repository.DEFAULT_MIN_SIMILARITY,
) -> tuple[list[KnowledgeModel], str]:
    hits, mode = await search_policy_hybrid(
        session,
        query,
        embeddings=embeddings,
        limit=limit,
        query_vector=query_vector,
        min_similarity=min_similarity,
    )
    return [hit.item for hit in hits], mode


__all__ = ["embed_query", "search_policy", "search_policy_hybrid"]
