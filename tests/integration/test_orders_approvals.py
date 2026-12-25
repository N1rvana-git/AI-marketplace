"""Purchase flow, stock safety and the human-approval workflow."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from src.app.core.exceptions import ApprovalRequiredError, BusinessRuleViolation, OutOfStockError
from src.app.modules.chat import approvals
from src.app.modules.chat.models import AgentApproval
from src.app.modules.orders import repository as orders_repository
from src.app.modules.orders import service as orders_service
from src.app.modules.users import repository as users_repository
from src.app.modules.users.models import UserModel
from tests.conftest import create_listing


async def _user(session, email: str):
    user = await users_repository.get_by_email(session, email)
    assert user is not None
    return user


def _legacy_approval_key(thread_id: str, action: str, payload: dict) -> str:
    """Build the pre-v2 key only for seeding and asserting legacy rows."""

    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(f"{thread_id}\x00{action}\x00{blob}".encode()).hexdigest()[:40]
    return f"approval:{thread_id}:{action}:{digest}"


@pytest.mark.asyncio
async def test_buy_decrements_stock_and_creates_order(
    client: AsyncClient, auth_headers: dict[str, str], second_user_headers: dict[str, str]
) -> None:
    created = await create_listing(client, auth_headers, price=100.0, inventory=2)

    response = await client.post(f"/items/{created['id']}/buy", headers=second_user_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["order_id"] > 0
    assert body["quantity"] == 1
    assert body["remaining_inventory"] == 1

    item = await client.get(f"/items/{created['id']}")
    assert item.json()["inventory"] == 1
    assert item.json()["is_sold"] is False


@pytest.mark.asyncio
async def test_oversell_is_rejected(
    client: AsyncClient, auth_headers: dict[str, str], second_user_headers: dict[str, str]
) -> None:
    created = await create_listing(client, auth_headers, inventory=1)

    first = await client.post(f"/items/{created['id']}/buy", headers=second_user_headers)
    assert first.status_code == 200
    second = await client.post(f"/items/{created['id']}/buy", headers=second_user_headers)
    assert second.status_code == 400
    assert second.json()["error"]["code"] == "OUT_OF_STOCK"

    item = await client.get(f"/items/{created['id']}")
    assert item.json()["inventory"] == 0
    assert item.json()["is_sold"] is True


@pytest.mark.asyncio
async def test_cannot_buy_own_listing(client: AsyncClient, auth_headers: dict[str, str]) -> None:
    created = await create_listing(client, auth_headers)
    response = await client.post(f"/items/{created['id']}/buy", headers=auth_headers)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_buy_is_idempotent(
    client: AsyncClient, auth_headers: dict[str, str], second_user_headers: dict[str, str]
) -> None:
    created = await create_listing(client, auth_headers, inventory=2)
    headers = {**second_user_headers, "X-Idempotency-Key": "buy-1"}

    first = await client.post(f"/items/{created['id']}/buy", headers=headers)
    second = await client.post(f"/items/{created['id']}/buy", headers=headers)

    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["order_id"] == second.json()["order_id"]
    assert second.headers.get("X-Idempotent-Replay") == "true"
    item = await client.get(f"/items/{created['id']}")
    assert item.json()["inventory"] == 1


@pytest.mark.asyncio
async def test_long_idempotency_key_is_hashed_before_storage(
    client: AsyncClient, auth_headers: dict[str, str], second_user_headers: dict[str, str]
) -> None:
    created = await create_listing(client, auth_headers, inventory=2)
    headers = {**second_user_headers, "X-Idempotency-Key": "k" * 128}

    first = await client.post(f"/items/{created['id']}/buy", headers=headers)
    second = await client.post(f"/items/{created['id']}/buy", headers=headers)

    assert first.status_code == 200, first.text
    assert first.json()["order_id"] == second.json()["order_id"]


@pytest.mark.asyncio
async def test_approval_threshold_blocks_large_orders_at_service_level(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    created = await create_listing(client, auth_headers, price=1500.0, inventory=3)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        with pytest.raises(ApprovalRequiredError) as excinfo:
            await orders_service.purchase(
                session,
                item_id=created["id"],
                buyer=buyer,
                settings=container.settings,
                address="上海市浦东新区联调路 1 号",
                require_approval=True,
            )
    details = excinfo.value.details
    assert details["amount"] == 1500.0
    assert details["threshold"] == container.settings.AGENT_APPROVAL_THRESHOLD
    assert details["item_name"] == created["name"]
    assert details["quantity"] == 1
    assert details["unit_price"] == 1500.0
    assert details["address"] == "上海市浦东新区联调路 1 号"

    # Nothing was reserved while waiting for approval.
    item = await client.get(f"/items/{created['id']}")
    assert item.json()["inventory"] == 3


@pytest.mark.asyncio
async def test_approval_payload_contract_and_read_consistency(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    created = await create_listing(client, auth_headers, price=1500.0, inventory=3)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        with pytest.raises(ApprovalRequiredError) as excinfo:
            await orders_service.purchase(
                session,
                item_id=created["id"],
                buyer=buyer,
                settings=container.settings,
                address="上海市浦东新区联调路 1 号",
                require_approval=True,
            )
        approval = await approvals.request_approval(
            session,
            thread_id="u2:contract",
            user_id=buyer.id,
            action="create_order",
            payload=excinfo.value.details,
            reason="超过自动授权额度",
            settings=container.settings,
        )

    status = await client.get("/items/ai/threads/u2:contract/status", headers=second_user_headers)
    pending = await client.get("/items/ai/approvals", headers=second_user_headers)

    status_item = next(
        item for item in status.json()["pending_approvals"] if item["approval_id"] == approval.id
    )
    list_item = next(item for item in pending.json() if item["approval_id"] == approval.id)
    # Both read endpoints must expose the exact same serialized record.
    assert status_item == list_item
    for field in ("item_name", "quantity", "unit_price", "amount", "threshold", "address"):
        assert field in status_item["payload"]
    assert status_item["payload"]["item_name"] == created["name"]
    # Naive SQLite datetimes are normalised to UTC; JS can parse the offset.
    assert status_item["expires_at"].endswith("+00:00")
    assert status_item["created_at"].endswith("+00:00")

    rejected = await client.post(
        "/items/ai/threads/u2:contract/resume",
        json={"approved": False, "approval_id": approval.id},
        headers=second_user_headers,
    )
    assert rejected.status_code == 200, rejected.text
    assert rejected.json()["status"] == "rejected"

    # A second decision gets a 409 carrying the id/status the UI needs to mark
    # the card invalid, and both read endpoints immediately agree it is gone.
    conflict = await client.post(
        "/items/ai/threads/u2:contract/resume",
        json={"approved": True, "approval_id": approval.id},
        headers=second_user_headers,
    )
    assert conflict.status_code == 409
    details = conflict.json()["error"]["details"]
    assert details["approval_id"] == approval.id
    assert details["status"] == "rejected"

    status_after = await client.get(
        "/items/ai/threads/u2:contract/status", headers=second_user_headers
    )
    pending_after = await client.get("/items/ai/approvals", headers=second_user_headers)
    assert status_after.json()["is_interrupted"] is False
    assert all(
        item["approval_id"] != approval.id for item in status_after.json()["pending_approvals"]
    )
    assert all(item["approval_id"] != approval.id for item in pending_after.json())


@pytest.mark.asyncio
async def test_resume_endpoint_completes_the_suspended_purchase(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    created = await create_listing(client, auth_headers, price=1500.0, inventory=3)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        try:
            await orders_service.purchase(
                session,
                item_id=created["id"],
                buyer=buyer,
                settings=container.settings,
                require_approval=True,
            )
        except ApprovalRequiredError as exc:
            details = exc.details
        approval = await approvals.request_approval(
            session,
            thread_id="u2:main",
            user_id=buyer.id,
            action="create_order",
            payload=details,
            reason="超过自动授权额度",
            settings=container.settings,
        )

    status = await client.get("/items/ai/threads/u2:main/status", headers=second_user_headers)
    assert status.status_code == 200
    assert status.json()["is_interrupted"] is True

    resume = await client.post(
        "/items/ai/threads/u2:main/resume",
        json={"approved": True, "approval_id": approval.id},
        headers=second_user_headers,
    )
    assert resume.status_code == 200, resume.text
    assert resume.json()["order_id"] > 0

    item = await client.get(f"/items/{created['id']}")
    assert item.json()["inventory"] == 2

    async with container.database.session() as session:
        order = await orders_repository.get_by_idempotency_key(session, f"approval:{approval.id}")
    assert order is not None

    replay = await client.post(
        "/items/ai/threads/u2:main/resume",
        json={"approved": True, "approval_id": approval.id},
        headers=second_user_headers,
    )
    assert replay.status_code == 409


@pytest.mark.asyncio
async def test_resume_requires_a_pending_approval(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.post(
        "/items/ai/threads/u1:main/resume",
        json={"approved": True},
        headers=auth_headers,
    )
    assert response.status_code == 409


@pytest.mark.asyncio
async def test_expired_approvals_are_closed(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    created = await create_listing(client, auth_headers, price=1500.0)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        approval = await approvals.request_approval(
            session,
            thread_id="u2:stale",
            user_id=buyer.id,
            action="create_order",
            payload={"item_id": created["id"], "quantity": 1, "address": "详细地址"},
            reason="stale",
            settings=container.settings,
        )
        approval.expires_at = datetime.now(UTC) - timedelta(hours=1)
        await session.commit()
        expired = await approvals.expire_stale(session)
        assert expired == 1

    resume = await client.post(
        "/items/ai/threads/u2:stale/resume",
        json={"approved": True, "approval_id": approval.id},
        headers=second_user_headers,
    )
    assert resume.status_code == 409


@pytest.mark.asyncio
async def test_approved_resume_marks_failed_when_stock_ran_out(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    """The approval and the purchase are one unit of work.

    A row must never stay ``approved`` with no order when the stock disappeared
    while the card was waiting; it has to become ``failed`` with the reason
    recorded and no order created for the approving buyer.
    """

    created = await create_listing(client, auth_headers, price=1500.0, inventory=1)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        buyer_id = buyer.id
        with pytest.raises(ApprovalRequiredError) as excinfo:
            await orders_service.purchase(
                session,
                item_id=created["id"],
                buyer=buyer,
                settings=container.settings,
                address="上海市浦东新区联调路 1 号",
                require_approval=True,
            )
        approval = await approvals.request_approval(
            session,
            thread_id="u2:out-of-stock",
            user_id=buyer.id,
            action="create_order",
            payload=excinfo.value.details,
            reason="超过自动授权额度",
            settings=container.settings,
        )
        approval_id = approval.id

    # Another buyer takes the last unit while the approval is pending.  The
    # purchase goes through the same service the HTTP endpoint uses, but from
    # its own session: the in-memory SQLite test database shares one connection
    # across sessions, so an immediately preceding HTTP request's teardown
    # could otherwise roll back this transaction.
    async with container.database.session() as session:
        competitor = UserModel(
            username="buyer3",
            email="buyer3@example.com",
            age=18,
            hashed_password="x",
            role="user",
        )
        session.add(competitor)
        await session.commit()
        await session.refresh(competitor)
        await orders_service.purchase(
            session,
            item_id=created["id"],
            buyer=competitor,
            settings=container.settings,
            quantity=1,
        )

    resume = await client.post(
        "/items/ai/threads/u2:out-of-stock/resume",
        json={"approved": True, "approval_id": approval_id},
        headers=second_user_headers,
    )
    assert resume.status_code == 400, resume.text
    error = resume.json()["error"]
    assert error["code"] == "OUT_OF_STOCK"
    assert error["details"]["approval_id"] == approval_id
    assert error["details"]["status"] == "failed"

    async with container.database.session() as session:
        row = await session.get(AgentApproval, approval_id)
        assert row is not None
        assert row.status == "failed"
        assert row.resolved_order_id is None
        assert row.decision_comment and "库存" in row.decision_comment
        # The approving buyer got no order; only the competing buyer's exists.
        assert await orders_repository.list_by_buyer(session, buyer_id) == []
        assert await orders_repository.count_for_item(session, created["id"]) == 1


@pytest.mark.asyncio
async def test_rejected_approval_is_replaced_by_a_new_pending_row(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    """Rejected history must never be replayed as an active approval card."""

    created = await create_listing(client, auth_headers, price=1500.0, inventory=2)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        buyer_id = buyer.id

    payload = {
        "item_id": created["id"],
        "item_name": created["name"],
        "quantity": 1,
        "unit_price": 1500.0,
        "amount": 1500.0,
        "threshold": container.settings.AGENT_APPROVAL_THRESHOLD,
        "address": "上海市浦东新区联调路 1 号",
    }

    async def request_again() -> AgentApproval:
        async with container.database.session() as session:
            return await approvals.request_approval(
                session,
                thread_id="u2:ghost",
                user_id=buyer_id,
                action="create_order",
                payload=dict(payload),
                reason="超过自动授权额度",
                settings=container.settings,
            )

    first = await request_again()
    reused = await request_again()
    assert reused.id == first.id
    assert reused.status == "pending"

    rejected = await client.post(
        "/items/ai/threads/u2:ghost/resume",
        json={"approved": False, "approval_id": first.id},
        headers=second_user_headers,
    )
    assert rejected.status_code == 200, rejected.text
    assert rejected.json()["status"] == "rejected"

    fresh = await request_again()
    assert fresh.id != first.id
    assert fresh.status == "pending"
    assert fresh.idempotency_key != first.idempotency_key

    async with container.database.session() as session:
        old = await session.get(AgentApproval, first.id)
        assert old is not None
        assert old.status == "rejected"
        pending = await approvals.list_pending(session, "u2:ghost", user_id=buyer_id)
        assert [item.id for item in pending] == [fresh.id]


@pytest.mark.asyncio
async def test_rejected_approval_with_64_char_thread_gets_a_new_bounded_pending_row(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    """An identical retry after rejection must create a bounded replacement row."""

    created = await create_listing(client, auth_headers, price=1500.0, inventory=2)
    container = started_app.state.container
    thread_id = "u2:" + "a" * 61
    assert len(thread_id) == 64

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        buyer_id = buyer.id

    payload = {
        "item_id": created["id"],
        "item_name": created["name"],
        "quantity": 1,
        "unit_price": 1500.0,
        "amount": 1500.0,
        "threshold": container.settings.AGENT_APPROVAL_THRESHOLD,
        "address": "上海市浦东新区联调路 1 号",
    }

    async def request_again() -> AgentApproval:
        async with container.database.session() as session:
            return await approvals.request_approval(
                session,
                thread_id=thread_id,
                user_id=buyer_id,
                action="create_order",
                payload=dict(payload),
                reason="超过自动授权额度",
                settings=container.settings,
            )

    first = await request_again()
    assert first.status == "pending"
    assert first.idempotency_key.startswith("approval:v2:")
    assert len(first.idempotency_key) == 76

    reused = await request_again()
    assert reused.id == first.id
    assert reused.status == "pending"
    assert reused.idempotency_key == first.idempotency_key

    rejected = await client.post(
        f"/items/ai/threads/{thread_id}/resume",
        json={"approved": False, "approval_id": first.id},
        headers=second_user_headers,
    )
    assert rejected.status_code == 200, rejected.text
    assert rejected.json()["status"] == "rejected"

    async with container.database.session() as session:
        old = await session.get(AgentApproval, first.id)
        assert old is not None
        assert old.status == "rejected"

    fresh = await request_again()
    assert fresh.id != first.id
    assert fresh.status == "pending"
    assert fresh.idempotency_key != first.idempotency_key
    assert fresh.idempotency_key.startswith("approval:v2:")
    assert len(fresh.idempotency_key) == 85

    async with container.database.session() as session:
        old = await session.get(AgentApproval, first.id)
        assert old is not None
        assert old.status == "rejected"
        pending = await approvals.list_pending(session, thread_id, user_id=buyer_id)
        assert [item.id for item in pending] == [fresh.id]


@pytest.mark.asyncio
async def test_expired_pending_approval_is_closed_before_being_replaced(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    created = await create_listing(client, auth_headers, price=1500.0)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        buyer_id = buyer.id

    payload = {"item_id": created["id"], "quantity": 1, "address": "上海市浦东新区联调路 1 号"}

    async with container.database.session() as session:
        first = await approvals.request_approval(
            session,
            thread_id="u2:expired-pending",
            user_id=buyer_id,
            action="create_order",
            payload=dict(payload),
            reason="超过自动授权额度",
            settings=container.settings,
        )
        first_id = first.id
        first.expires_at = datetime.now(UTC) - timedelta(hours=1)
        await session.commit()

    async with container.database.session() as session:
        fresh = await approvals.request_approval(
            session,
            thread_id="u2:expired-pending",
            user_id=buyer_id,
            action="create_order",
            payload=dict(payload),
            reason="超过自动授权额度",
            settings=container.settings,
        )
        assert fresh.id != first_id
        assert fresh.status == "pending"

        old = await session.get(AgentApproval, first_id)
        assert old is not None
        assert old.status == "expired"


@pytest.mark.asyncio
async def test_legacy_pending_approval_is_reused_without_key_upgrade(
    client: AsyncClient,
    started_app,
    second_user_headers: dict[str, str],
) -> None:
    container = started_app.state.container
    thread_id = "u2:legacy-pending"
    action = "create_order"
    payload = {"item_id": 1, "quantity": 1, "address": "上海市浦东新区联调路 1 号"}
    legacy_key = _legacy_approval_key(thread_id, action, payload)
    assert legacy_key.startswith(f"approval:{thread_id}:{action}:")
    assert len(legacy_key.rsplit(":", 1)[1]) == 40

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        legacy = AgentApproval(
            thread_id=thread_id,
            idempotency_key=legacy_key,
            user_id=buyer.id,
            action=action,
            status="pending",
            payload=json.dumps(payload, ensure_ascii=False),
            reason="旧版待审批",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        session.add(legacy)
        await session.commit()
        await session.refresh(legacy)
        legacy_id = legacy.id

    async with container.database.session() as session:
        reused = await approvals.request_approval(
            session,
            thread_id=thread_id,
            user_id=buyer.id,
            action=action,
            payload=dict(payload),
            reason="相同身份的再次请求",
            settings=container.settings,
        )
        assert reused.id == legacy_id
        assert reused.status == "pending"
        assert reused.idempotency_key == legacy_key
        rows = (
            (
                await session.execute(
                    select(AgentApproval).where(AgentApproval.thread_id == thread_id)
                )
            )
            .scalars()
            .all()
        )
        assert [row.id for row in rows] == [legacy_id]
        assert [row.id for row in await approvals.list_pending(session, thread_id)] == [legacy_id]


@pytest.mark.asyncio
async def test_legacy_rejected_approval_does_not_block_v2_pending_row(
    client: AsyncClient,
    started_app,
    second_user_headers: dict[str, str],
) -> None:
    container = started_app.state.container
    thread_id = "u2:legacy-rejected"
    action = "create_order"
    payload = {"item_id": 2, "quantity": 1, "address": "上海市浦东新区联调路 1 号"}
    legacy_key = _legacy_approval_key(thread_id, action, payload)
    decided_at = datetime.now(UTC) - timedelta(minutes=5)

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        legacy = AgentApproval(
            thread_id=thread_id,
            idempotency_key=legacy_key,
            user_id=buyer.id,
            action=action,
            status="rejected",
            payload=json.dumps(payload, ensure_ascii=False),
            reason="旧版已拒绝",
            decision_comment="旧版人工拒绝",
            decided_at=decided_at,
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        session.add(legacy)
        await session.commit()
        await session.refresh(legacy)
        legacy_id = legacy.id

    async with container.database.session() as session:
        fresh = await approvals.request_approval(
            session,
            thread_id=thread_id,
            user_id=buyer.id,
            action=action,
            payload=dict(payload),
            reason="旧记录被拒后重新申请",
            settings=container.settings,
        )
        assert fresh.id != legacy_id
        assert fresh.status == "pending"
        assert fresh.idempotency_key.startswith("approval:v2:")
        assert len(fresh.idempotency_key) == 76
        assert re.fullmatch(r"approval:v2:[0-9a-f]{64}", fresh.idempotency_key)

        old = await session.get(AgentApproval, legacy_id)
        assert old is not None
        assert old.status == "rejected"
        assert old.idempotency_key == legacy_key
        assert old.decision_comment == "旧版人工拒绝"
        rows = (
            (
                await session.execute(
                    select(AgentApproval).where(AgentApproval.thread_id == thread_id)
                )
            )
            .scalars()
            .all()
        )
        assert {row.id for row in rows} == {legacy_id, fresh.id}
        assert [row.id for row in await approvals.list_pending(session, thread_id)] == [fresh.id]


@pytest.mark.asyncio
async def test_purchase_rejects_demand_listings(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    created = await create_listing(client, auth_headers, is_offer=False)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        with pytest.raises(BusinessRuleViolation):
            await orders_service.purchase(
                session,
                item_id=created["id"],
                buyer=buyer,
                settings=container.settings,
            )


@pytest.mark.asyncio
async def test_out_of_stock_error_code(
    client: AsyncClient,
    started_app,
    auth_headers: dict[str, str],
    second_user_headers: dict[str, str],
) -> None:
    created = await create_listing(client, auth_headers, inventory=0)
    container = started_app.state.container

    async with container.database.session() as session:
        buyer = await _user(session, "buyer2@example.com")
        with pytest.raises((OutOfStockError, BusinessRuleViolation)):
            await orders_service.purchase(
                session,
                item_id=created["id"],
                buyer=buyer,
                settings=container.settings,
            )
