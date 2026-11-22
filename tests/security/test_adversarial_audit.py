"""Adversarial security audit: the six production holes, tested hostilely.

Every test here drives the **real** FastAPI app, the real middleware stack, the
real SQLAlchemy session/transaction and the real storage adapter.  Nothing is
mocked away: the only injected object is a deliberately *failing* agent runtime
(an unavailable upstream is an input, not a stubbed security check) and, for the
approval race, a fault injector that runs the real ``purchase`` and then performs
the reconciler's own competing write.

Scenarios covered:

1. the 1 MiB JSON cap must not block a multi-MiB multipart photo upload;
2. a RIFF container that is not WebP must not pass magic-byte validation;
3. the public profile endpoint must not leak e-mail or role;
4. logout must revoke access *and* refresh tokens immediately;
5. refresh must not extend a session past its absolute lifetime;
6. a lost approval fence must roll the order and the stock change back;
7. unbounded history pagination must be rejected;
8. SSE error frames must carry the same trace id as the response.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import func, select, update
from src.app.modules.chat.models import APPROVAL_EXECUTING, APPROVAL_FAILED, AgentApproval
from src.app.modules.chat.service import ChatDeps, ChatService
from src.app.modules.chat.stream_runtime import AgentEvent
from src.app.modules.orders import service as orders_service
from src.app.modules.orders.models import OrderModel
from src.app.modules.users import repository as users_repository
from src.app.shared.deps import get_chat_service
from tests.conftest import create_listing, register_and_login

SSE_HEADERS = {"Accept": "text/event-stream"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MIB = 1024 * 1024


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _png(size_bytes: int) -> bytes:
    """A structurally valid PNG header followed by filler of the exact size."""

    assert size_bytes > len(PNG_SIGNATURE)
    return PNG_SIGNATURE + b"\x00" * (size_bytes - len(PNG_SIGNATURE))


def _frames(body: str) -> list[tuple[str | None, str, dict[str, Any]]]:
    """Parse SSE frames into ``(id, event, data)`` triples."""

    parsed: list[tuple[str | None, str, dict[str, Any]]] = []
    for block in body.split("\n\n"):
        lines = [line for line in block.splitlines() if line]
        if not lines:
            continue
        event_id: str | None = None
        event = "message"
        data: dict[str, Any] | None = None
        for line in lines:
            if line.startswith("id: "):
                event_id = line[4:]
            elif line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if data is not None:
            parsed.append((event_id, event, data))
    return parsed


class FailingAgentRuntime:
    """Upstream failure: the first ``run`` step raises, so the worker emits error."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error or RuntimeError("upstream LLM provider failed")
        self.calls = 0

    async def run(
        self,
        *,
        user_id: int,
        user_name: str,
        thread_id: str,
        messages: list[dict[str, Any]],
        cancel_event: Any,
    ) -> AsyncIterator[AgentEvent]:
        self.calls += 1
        raise self.error
        yield AgentEvent("done", {})  # pragma: no cover - makes this a generator


def _override_chat_service(app: FastAPI, runtime: Any) -> ChatService:
    container = app.state.container
    service = ChatService(
        deps=ChatDeps(
            settings=container.settings,
            database=container.database,
            runtime=runtime,
            buffer=container.stream_buffer,
            locks=container.locks,
            idempotency=container.idempotency,
        )
    )
    app.dependency_overrides[get_chat_service] = lambda: service
    return service


async def _request_approval(
    session: Any, container: Any, *, item_id: int, buyer_id: int, thread_id: str
) -> AgentApproval:
    """Create a real pending approval for a purchase above the auto-approve cap."""

    from src.app.modules.chat import approvals

    return await approvals.request_approval(
        session,
        thread_id=thread_id,
        user_id=buyer_id,
        action="create_order",
        payload={
            "item_id": item_id,
            "item_name": "测试商品",
            "quantity": 1,
            "unit_price": 1500.0,
            "amount": 1500.0,
            "threshold": container.settings.AGENT_APPROVAL_THRESHOLD,
            "address": "上海市浦东新区联调路 1 号",
        },
        reason="超过自动授权额度",
        settings=container.settings,
    )


# --------------------------------------------------------------------------- #
# 1. Path-aware body-size limits
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_real_2mb_image_upload_passes_while_2mb_json_body_is_413(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """A phone photo must reach the upload handler; JSON stays at 1 MiB.

    The middleware runs *before* routing, so a 1 MiB blanket cap used to reject
    every real image regardless of ``storage.save``'s own 10 MiB limit.
    """

    image = _png(2 * MIB)
    upload = await client.post(
        "/items/upload-image",
        files={"file": ("photo.png", image, "image/png")},
        headers=auth_headers,
    )
    assert upload.status_code == 200, upload.text
    assert upload.json()["url"].startswith("/uploads/items/")

    # ~1.5 MiB of JSON: above MAX_REQUEST_BYTES (1 MiB), below MAX_UPLOAD_BYTES.
    oversized_json = await client.post(
        "/items",
        json={"name": "x" * (1_500_000), "price": 10.0},
        headers=auth_headers,
    )
    assert oversized_json.status_code == 413, oversized_json.text
    body = oversized_json.json()
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert body["error"]["details"]["max_bytes"] == MIB


# --------------------------------------------------------------------------- #
# 2. WebP magic-byte validation
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_spoofed_webp_riff_payload_is_rejected(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """``RIFF....WAVE`` renamed to ``.webp`` must not be stored as an image."""

    spoof = b"RIFF\x00\x00\x00\x00WAVEfmt "
    response = await client.post(
        "/items/upload-image",
        files={"file": ("evil.webp", spoof, "image/webp")},
        headers=auth_headers,
    )
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "BUSINESS_RULE_VIOLATION"


# --------------------------------------------------------------------------- #
# 3. Anonymous profile enumeration
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_public_user_profile_redacts_pii_and_role(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    me = await client.get("/auth/me", headers=auth_headers)
    user_id = me.json()["id"]

    # Anonymous caller: no Authorization header at all.
    response = await client.get(f"/users/{user_id}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"] == user_id
    assert body["username"]
    assert set(body) == {"id", "username", "created_at"}
    assert "email" not in body
    assert "role" not in body


# --------------------------------------------------------------------------- #
# 4. Logout revokes everything immediately
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_logout_immediately_revokes_access_and_refresh_tokens(client: AsyncClient) -> None:
    headers = await register_and_login(client, email="revoke-me@example.com")
    assert (await client.get("/auth/me", headers=headers)).status_code == 200

    logout = await client.post("/auth/logout", headers=headers)
    assert logout.status_code == 200, logout.text
    assert logout.json()["token_version"] >= 2

    revoked_access = await client.get("/auth/me", headers=headers)
    assert revoked_access.status_code == 401
    assert revoked_access.json()["error"]["code"] == "UNAUTHORIZED"

    revoked_refresh = await client.post("/auth/refresh", headers=headers)
    assert revoked_refresh.status_code == 401
    assert revoked_refresh.json()["error"]["code"] == "UNAUTHORIZED"

    # A brand-new login starts a new generation and works normally.
    fresh_login = await client.post(
        "/token", data={"username": "revoke-me@example.com", "password": "Password123"}
    )
    assert fresh_login.status_code == 200, fresh_login.text
    fresh_headers = {"Authorization": f"Bearer {fresh_login.json()['access_token']}"}
    fresh_me = await client.get("/auth/me", headers=fresh_headers)
    assert fresh_me.status_code == 200
    assert fresh_me.json()["email"] == "revoke-me@example.com"


# --------------------------------------------------------------------------- #
# 5. Bounded session renewal
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_refresh_token_cannot_extend_past_absolute_session_lifetime(
    client: AsyncClient, started_app: FastAPI
) -> None:
    headers = await register_and_login(client, email="stale-session@example.com")
    me = await client.get("/auth/me", headers=headers)
    user_id = me.json()["id"]
    container = started_app.state.container
    lifetime = container.settings.REFRESH_TOKEN_EXPIRE_MINUTES * 60
    orig_iat = int(time.time()) - lifetime - 60

    # The access token itself is still perfectly valid (1h >>> 60s of overtime).
    stale = container.token_service.create_access_token(
        user_id, role=me.json()["role"], token_version=1, orig_iat=orig_iat
    )
    stale_headers = {"Authorization": f"Bearer {stale}"}
    assert container.token_service.decode_token(stale)["orig_iat"] == orig_iat
    assert (await client.get("/auth/me", headers=stale_headers)).status_code == 200

    refresh = await client.post("/auth/refresh", headers=stale_headers)
    assert refresh.status_code == 401, refresh.text
    assert refresh.json()["error"]["code"] == "UNAUTHORIZED"
    assert refresh.json()["error"]["details"]["reason"] == "absolute_session_lifetime_exceeded"


# --------------------------------------------------------------------------- #
# 6. Approval fencing (reconciler wins the race)
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_approval_fencing_rolls_back_order_when_reconciler_won_race(
    client: AsyncClient,
    started_app: FastAPI,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The order insert and the stock decrement share the approval transaction.

    The fault injector below runs the *real* ``purchase`` and then performs the
    reconciler's competing ``executing -> failed`` write before ``decide`` can
    write ``approved`` back.  Exactly the production race: the fencing CAS must
    match zero rows, and the rollback must withdraw both side effects.
    """

    created = await create_listing(client, auth_headers, price=1500.0, inventory=3)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await users_repository.get_by_email(session, "buyer2@example.com")
        assert buyer is not None
        approval = await _request_approval(
            session,
            container,
            item_id=created["id"],
            buyer_id=buyer.id,
            thread_id="u2:fencing",
        )
        approval_id = approval.id

    real_purchase = orders_service.purchase

    async def _racing_purchase(session: Any, **kwargs: Any) -> Any:
        result = await real_purchase(session, **kwargs)
        # The reconciler won the fence while the worker held the row.
        await session.execute(
            update(AgentApproval)
            .where(AgentApproval.id == approval_id, AgentApproval.status == APPROVAL_EXECUTING)
            .values(
                status=APPROVAL_FAILED,
                decision_comment="reconciler: no order was visible",
            )
            .execution_options(synchronize_session=False)
        )
        return result

    monkeypatch.setattr(orders_service, "purchase", _racing_purchase)

    resume = await client.post(
        "/items/ai/threads/u2:fencing/resume",
        json={"approved": True, "approval_id": approval_id},
        headers=second_user_headers,
    )
    assert resume.status_code == 409, resume.text
    error = resume.json()["error"]
    assert error["code"] == "CONFLICT"
    assert "审批执行超时已终止" in error["message"]

    # The stock reservation was rolled back together with the order insert.
    item = await client.get(f"/items/{created['id']}")
    assert item.json()["inventory"] == 3

    async with container.database.session() as session:
        order_count = await session.scalar(select(func.count()).select_from(OrderModel))
        assert order_count == 0
        row = await session.get(AgentApproval, approval_id)
        assert row is not None
        assert row.status != "approved"
        assert row.resolved_order_id is None


# --------------------------------------------------------------------------- #
# 7. Unbounded pagination
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_unbounded_history_limit_is_rejected_422(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    for params in ({"limit": 999_999}, {"skip": -1}, {"limit": 0}):
        response = await client.get("/items/ai/history", params=params, headers=auth_headers)
        assert response.status_code == 422, (params, response.text)
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"

    # The documented bounds themselves stay valid (no over-restriction).
    ok = await client.get(
        "/items/ai/history", params={"skip": 0, "limit": 100}, headers=auth_headers
    )
    assert ok.status_code == 200, ok.text


# --------------------------------------------------------------------------- #
# 8. SSE error trace id
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_sse_error_event_carries_non_empty_trace_id(
    client: AsyncClient, started_app: FastAPI, auth_headers: dict[str, str]
) -> None:
    runtime = FailingAgentRuntime()
    _override_chat_service(started_app, runtime)
    trace_id = "adv-trace-8f3c1d"

    response = await client.post(
        "/items/ai/agent/stream",
        json={"message": "触发上游失败"},
        headers={
            **auth_headers,
            **SSE_HEADERS,
            "X-Trace-ID": trace_id,
            "X-Idempotency-Key": "adv-error-1",
            "X-Thread-ID": "u1:adv-error",
        },
    )
    assert response.status_code == 200, response.text

    frames = _frames(response.text)
    errors = [data for _id, event, data in frames if event == "error"]
    assert errors, response.text
    payload = errors[0]
    assert payload["code"] == "AGENT_FAILED"
    assert payload["trace_id"] == trace_id
    assert payload["trace_id"] != ""
    # One correlation id for the frame, the response headers and the logs.
    assert response.headers["X-Trace-ID"] == trace_id
    assert runtime.calls == 1
