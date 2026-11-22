"""H4 production-bug regression suite (pool safety, degradation, recall).

These five tests pin the exact failure modes found in the Docker + Ollama
``bge-m3`` load test.  Every test is offline and deterministic:

* C1  ten concurrent SSE streams hold **zero** DB sessions while streaming;
* C2  a rejecting/timing-out embedding provider degrades search to lexical and
  the circuit breaker removes all further upstream calls;
* C3  a genuine 0.4916 semantic hit with zero literal overlap is returned with
  ``match_reason == "semantic"`` while < 0.25 noise is filtered;
* C4  ``GET /version`` renders its boolean fields (no ResponseValidationError);
* C5  an unhandled 500 keeps a non-empty ``trace_id`` in both body and header.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from src.app.core.config import Settings
from src.app.modules.chat.service import ChatDeps, ChatService
from src.app.modules.chat.tools import ToolContext, ToolDeps, execute_tool
from src.app.modules.items import repository as items_repository
from src.app.modules.items import service as items_service
from src.app.modules.items.models import ItemModel
from src.app.shared.deps import get_chat_service
from src.app.shared.embeddings import EmbeddingClient

SSE_HEADERS = {"Accept": "text/event-stream"}


# --------------------------------------------------------------------------- #
# C1 - SSE must not pin a pooled DB connection
# --------------------------------------------------------------------------- #
class _GatedSSERuntime:
    """Runtime that parks every stream mid-generation until released."""

    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.waiting = 0
        self.calls = 0
        self.all_waiting = asyncio.Event()
        self.release = asyncio.Event()

    async def run(
        self,
        *,
        user_id: int,
        user_name: str,
        thread_id: str,
        messages: list[dict[str, Any]],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[Any]:
        from src.app.modules.chat.stream_runtime import AgentEvent

        self.calls += 1
        self.waiting += 1
        if self.waiting >= self.expected:
            self.all_waiting.set()
        yield AgentEvent("token", {"text": "第一段"})
        await self.release.wait()
        if cancel_event.is_set():
            yield AgentEvent("aborted", {"reason": "client_disconnected"})
            return
        yield AgentEvent("token", {"text": "第二段"})
        yield AgentEvent("done", {"steps": 1})


class _SessionTracker:
    """Counts open ``database.session()`` context managers."""

    def __init__(self, database: Any) -> None:
        self._original = database.session
        self.active = 0
        self.peak = 0
        # In-memory SQLite shares one connection: serialize session bodies so
        # the 10 concurrent streams cannot interleave a transaction.
        self._lock = asyncio.Lock()

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                async with self._original() as inner:
                    yield inner
            finally:
                self.active -= 1


@pytest.mark.asyncio
async def test_sse_stream_releases_db_connection_before_streaming(
    client: AsyncClient,
    started_app: FastAPI,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streams = 10
    runtime = _GatedSSERuntime(expected=streams)
    container = started_app.state.container
    service = ChatService(
        deps=ChatDeps(
            settings=container.settings,
            database=container.database,
            runtime=runtime,  # type: ignore[arg-type]
            buffer=container.stream_buffer,
            locks=container.locks,
            idempotency=container.idempotency,
        )
    )
    started_app.dependency_overrides[get_chat_service] = lambda: service

    tracker = _SessionTracker(container.database)
    monkeypatch.setattr(container.database, "session", tracker.session)

    responses = []
    try:
        tasks = [
            asyncio.create_task(
                client.post(
                    "/items/ai/agent/stream",
                    json={"message": f"并发流 {index}"},
                    headers={
                        **auth_headers,
                        **SSE_HEADERS,
                        "X-Idempotency-Key": f"h4-pool-{index}",
                        "X-Thread-ID": f"h4-pool-{index}",
                    },
                )
            )
            for index in range(streams)
        ]
        # All 10 responses are being written token-by-token; the handlers have
        # long returned, so no request-scoped DB session may remain checked out.
        await asyncio.wait_for(runtime.all_waiting.wait(), timeout=20)
        assert tracker.active == 0, f"{tracker.active} DB sessions were pinned during streaming"

        runtime.release.set()
        responses = await asyncio.gather(*tasks)
    finally:
        runtime.release.set()
        await service.shutdown(grace_seconds=2.0)

    assert len(responses) == streams
    assert all(response.status_code == 200 for response in responses), [
        response.text for response in responses if response.status_code != 200
    ]
    assert all("event: done" in response.text for response in responses)


# --------------------------------------------------------------------------- #
# C2 - embedding failure degrades to lexical + trips the circuit breaker
# --------------------------------------------------------------------------- #
class _ScriptedEmbeddingUpstream:
    """Fake httpx client: returns 403 or raises ReadTimeout, counting calls."""

    def __init__(self, behaviour: str) -> None:
        self.behaviour = behaviour
        self.calls = 0

    async def post(self, *args: object, **kwargs: object) -> httpx.Response:
        self.calls += 1
        if self.behaviour == "403":
            return httpx.Response(
                status_code=403,
                request=httpx.Request("POST", "https://embedding.test/embeddings"),
                text="forbidden",
            )
        raise httpx.ReadTimeout("embedding upstream timed out")


class _FakeHTTPPool:
    def __init__(self, upstream: _ScriptedEmbeddingUpstream) -> None:
        self.upstream = upstream

    def client(self, *args: object, **kwargs: object) -> _ScriptedEmbeddingUpstream:
        return self.upstream


def _embedding_settings(base: Settings) -> Settings:
    return base.model_copy(
        update={
            "EMBEDDING_ENABLED": True,
            "ZHIPUAI_API_KEY": "test-embedding-key",
            "EMBEDDING_MAX_RETRIES": 2,
            "EMBEDDING_CIRCUIT_FAILURE_THRESHOLD": 3,
            "EMBEDDING_CIRCUIT_COOLDOWN_SECONDS": 60.0,
            "LLM_RETRY_BASE_DELAY": 0.0,
        }
    )


async def _seed_keyboard(started_app: FastAPI) -> int:
    async with started_app.state.container.database.session() as session:
        item = ItemModel(name="罗技机械键盘", price=299.0, is_offer=True, inventory=1)
        session.add(item)
        await session.commit()
        await session.refresh(item)
        return item.id


def _tool_context(started_app: FastAPI, embeddings: Any) -> ToolContext:
    container = started_app.state.container
    return ToolContext(
        deps=ToolDeps(
            settings=container.settings,
            database=container.database,
            embeddings=embeddings,
            vision=None,
            dispatcher=None,
        ),
        user_id=1,
        thread_id="h4:degrade",
        tool_call_id="call_degrade",
    )


@pytest.mark.asyncio
async def test_search_items_degrades_to_lexical_and_trips_embedding_circuit_breaker(
    started_app: FastAPI,
) -> None:
    item_id = await _seed_keyboard(started_app)
    settings = _embedding_settings(started_app.state.container.settings)

    # --- deterministic 4xx: one call, no retry, breaker opens immediately ---
    forbidden_upstream = _ScriptedEmbeddingUpstream("403")
    forbidden = EmbeddingClient(settings, _FakeHTTPPool(forbidden_upstream))  # type: ignore[arg-type]
    ctx = _tool_context(started_app, forbidden)

    payload = await execute_tool("search_items", {"query": "机械键盘"}, ctx)
    body = json.loads(payload)
    assert body["status"] == "ok"
    assert body["mode"] == "lexical"
    assert item_id in {item["id"] for item in body["results"]}
    assert forbidden_upstream.calls == 1  # 403 is never retried
    assert forbidden.circuit_open is True

    # While the breaker is open: zero upstream calls, still a lexical answer.
    second = json.loads(await execute_tool("search_items", {"query": "键盘"}, ctx))
    assert second["status"] == "ok"
    assert second["mode"] == "lexical"
    assert forbidden_upstream.calls == 1
    assert forbidden.circuit_open is True

    # --- timeouts are retried at most twice, then the breaker opens ---
    timeout_upstream = _ScriptedEmbeddingUpstream("timeout")
    timeout = EmbeddingClient(settings, _FakeHTTPPool(timeout_upstream))  # type: ignore[arg-type]
    timeout_ctx = _tool_context(started_app, timeout)

    degraded = json.loads(await execute_tool("search_items", {"query": "机械键盘"}, timeout_ctx))
    assert degraded["status"] == "ok"
    assert degraded["mode"] == "lexical"
    assert item_id in {item["id"] for item in degraded["results"]}
    assert timeout_upstream.calls == 1 + settings.EMBEDDING_MAX_RETRIES
    assert timeout.circuit_open is True

    await execute_tool("search_items", {"query": "键盘"}, timeout_ctx)
    assert timeout_upstream.calls == 1 + settings.EMBEDDING_MAX_RETRIES


# --------------------------------------------------------------------------- #
# C3 - semantic recall must ignore the literal keyword filter
# --------------------------------------------------------------------------- #
def _vector_with_cosine(cosine: float, dimension: int = 1024) -> list[float]:
    """Unit vector whose cosine similarity to ``[1, 0, 0, ...]`` is exact."""

    return [cosine, math.sqrt(max(0.0, 1.0 - cosine * cosine)), *([0.0] * (dimension - 2))]


@pytest.mark.asyncio
async def test_zero_lexical_overlap_semantic_search_is_not_blocked_by_keyword_filter(
    started_app: FastAPI,
) -> None:
    container = started_app.state.container
    query = "打 CS2 用的高刷屏幕"
    query_vector = _vector_with_cosine(1.0)

    async with container.database.session() as session:
        display = ItemModel(
            name="卓威 240Hz 电竞显示器",
            price=1899.0,
            is_offer=True,
            inventory=1,
            embedding=_vector_with_cosine(0.4916),
        )
        noise = ItemModel(
            name="普通办公显示器",
            price=500.0,
            is_offer=True,
            inventory=1,
            embedding=_vector_with_cosine(0.15),
        )
        session.add_all([display, noise])
        await session.commit()
        await session.refresh(display)
        await session.refresh(noise)
        display_id, noise_id = display.id, noise.id

        # The cosine maths itself is asserted (0.4916), not guessed.
        semantic = await items_repository.search_by_text_embedding(
            session, query_vector, limit=5, min_similarity=0.35
        )
        assert [item.id for item, _score in semantic] == [display_id]
        assert abs(semantic[0][1] - 0.4916) < 1e-4

        # An explicit ``keyword`` is the natural-language sentence: it matches
        # no listing name, yet the semantic leg must still return the display.
        hits, mode = await items_service.search_by_text_hybrid(
            session,
            query,
            embeddings=None,
            vision=None,
            keyword=query,
            limit=5,
            query_vector=query_vector,
            min_similarity=container.settings.EMBEDDING_MIN_SIMILARITY,
        )

    assert mode == "hybrid"
    assert [hit.item.id for hit in hits] == [display_id]
    assert hits[0].match_reason == "semantic"
    assert hits[0].semantic_rank == 1
    assert noise_id not in {hit.item.id for hit in hits}


# --------------------------------------------------------------------------- #
# C4 - /version renders typed booleans instead of 500
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_version_endpoint_returns_200_with_typed_booleans(client: AsyncClient) -> None:
    response = await client.get("/version")

    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body["app_name"], str)
    assert isinstance(body["version"], str)
    assert isinstance(body["environment"], str)
    assert isinstance(body["agent_runtime"], str)
    for key in ("langgraph_enabled", "tasks_eager", "vision_enabled", "debug"):
        assert isinstance(body[key], bool), f"{key} is {type(body[key]).__name__}, not bool"


# --------------------------------------------------------------------------- #
# C5 - unhandled 500 keeps the trace id in the body and the header
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_unhandled_exception_preserves_trace_id(
    started_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _explode(*args: object, **kwargs: object) -> Any:
        raise RuntimeError("intentional H4 failure")

    monkeypatch.setattr(items_service, "list_items", _explode)
    inbound_trace = "h4-trace-0123456789"

    transport = ASGITransport(app=started_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as api:
        response = await api.get("/items", headers={"X-Trace-ID": inbound_trace})

    assert response.status_code == 500, response.text
    body = response.json()
    assert body["error"]["code"] == "INTERNAL_ERROR"
    assert body["error"]["trace_id"]
    assert body["error"]["trace_id"] == inbound_trace
    assert response.headers["X-Trace-ID"] == body["error"]["trace_id"]
