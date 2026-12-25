"""Real PostgreSQL regression for approval retries at the 64-character thread boundary."""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import delete
from sqlalchemy.engine import make_url
from src.app.core.config import Settings
from src.app.core.database import Database
from src.app.modules.chat import approvals
from src.app.modules.chat.models import (
    APPROVAL_PENDING,
    APPROVAL_REJECTED,
    AgentApproval,
)
from src.app.modules.users.models import UserModel

pytestmark = pytest.mark.skipif(
    not os.getenv("POSTGRES_RAW_DSN"),
    reason="set POSTGRES_RAW_DSN to a PostgreSQL DSN to run the real approval regression",
)


def _asyncpg_url(raw_dsn: str) -> str:
    url = make_url(raw_dsn)
    assert url.get_backend_name() == "postgresql"
    return url.set(drivername="postgresql+asyncpg").render_as_string(hide_password=False)


@pytest.mark.asyncio
async def test_retry_after_rejection_with_64_char_thread_persists_in_postgres(
    settings: Settings,
) -> None:
    pg_settings = settings.model_copy(
        update={"DATABASE_URL": _asyncpg_url(os.environ["POSTGRES_RAW_DSN"])}
    )
    database = Database(pg_settings)
    user_id: int | None = None
    run_token = uuid.uuid4().hex
    thread_id = f"pg64-{run_token}-".ljust(64, "x")
    assert len(thread_id) == 64
    payload = {
        "item_id": 1,
        "item_name": "真实 PostgreSQL 审批幂等回归",
        "quantity": 1,
        "unit_price": 1500.0,
        "amount": 1500.0,
        "threshold": pg_settings.AGENT_APPROVAL_THRESHOLD,
        "address": "上海市浦东新区联调路 1 号",
    }

    async def request_again() -> AgentApproval:
        assert user_id is not None
        async with database.session() as session:
            return await approvals.request_approval(
                session,
                thread_id=thread_id,
                user_id=user_id,
                action="create_order",
                payload=dict(payload),
                reason="超过自动授权额度",
                settings=pg_settings,
            )

    try:
        async with database.session() as session:
            user = UserModel(
                username="approval-key-pg-regression",
                email=f"approval-key-pg-{run_token}@example.com",
                age=18,
                hashed_password="x",
                role="user",
            )
            session.add(user)
            await session.commit()
            await session.refresh(user)
            user_id = user.id

        first = await request_again()
        assert first.status == APPROVAL_PENDING
        assert len(first.idempotency_key) <= 128

        reused = await request_again()
        assert reused.id == first.id
        assert reused.status == APPROVAL_PENDING
        assert reused.idempotency_key == first.idempotency_key

        async with database.session() as session:
            actor = await session.get(UserModel, user_id)
            assert actor is not None
            decision = await approvals.decide(
                session,
                approval_id=first.id,
                approve=False,
                actor=actor,
                comment="真实 PostgreSQL 回归：拒绝后原样重提",
                settings=pg_settings,
            )
        assert decision.status == APPROVAL_REJECTED

        async with database.session() as session:
            rejected = await session.get(AgentApproval, first.id)
            assert rejected is not None
            assert rejected.status == APPROVAL_REJECTED

        fresh = await request_again()
        assert fresh.id != first.id
        assert fresh.status == APPROVAL_PENDING
        assert fresh.idempotency_key != first.idempotency_key
        assert first.idempotency_key.startswith("approval:v2:")
        assert len(first.idempotency_key) == 76
        assert fresh.idempotency_key.startswith("approval:v2:")
        assert len(fresh.idempotency_key) == 85
        assert len(fresh.idempotency_key.encode("utf-8")) <= 128

        async with database.session() as session:
            old = await session.get(AgentApproval, first.id)
            assert old is not None
            assert old.status == APPROVAL_REJECTED
            pending = await approvals.list_pending(session, thread_id, user_id=user_id)
            assert [approval.id for approval in pending] == [fresh.id]
    finally:
        if user_id is not None:
            async with database.session() as session:
                await session.execute(delete(AgentApproval).where(AgentApproval.user_id == user_id))
                await session.execute(delete(UserModel).where(UserModel.id == user_id))
                await session.commit()
        await database.dispose()
