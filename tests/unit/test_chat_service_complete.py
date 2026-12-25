"""ChatService.complete pending-conflict handling without optional runtimes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from sqlalchemy import select
from src.app.core.exceptions import ConflictError
from src.app.core.idempotency import InMemoryIdempotencyStore
from src.app.modules.chat.models import ChatRecord
from src.app.modules.chat.service import ChatDeps, ChatService
from src.app.modules.chat.stream import InMemoryStreamBuffer, ThreadLockManager
from src.app.modules.chat.stream_runtime import AgentEvent
from src.app.modules.users.models import UserModel

PENDING_APPROVAL_REPLY = "当前会话有待处理的人工审批，请先完成审批后再继续对话。"


class LazyConflictRuntime:
    """Raise from an async generator's first __anext__, as LangGraph does."""

    def __init__(
        self,
        *,
        error: ConflictError | None = None,
        interrupt: dict[str, Any] | None = None,
    ) -> None:
        self.error = error
        self.interrupt = interrupt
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
        if self.error is not None:
            raise self.error
        if self.interrupt is not None:
            yield AgentEvent("interrupt_required", self.interrupt)
        yield AgentEvent("done", {"steps": 1})


async def _service_and_buyer(
    started_app: Any,
    settings: Any,
    *,
    email: str,
    runtime: LazyConflictRuntime,
) -> tuple[Any, ChatService]:
    container = started_app.state.container
    async with container.database.session() as session:
        buyer = UserModel(email=email, username=email.split("@")[0], hashed_password="x")
        session.add(buyer)
        await session.commit()
        await session.refresh(buyer)
    service = ChatService(
        deps=ChatDeps(
            settings=settings,
            database=container.database,
            runtime=runtime,  # type: ignore[arg-type]
            buffer=InMemoryStreamBuffer(),
            locks=ThreadLockManager(redis_manager=None),
            idempotency=InMemoryIdempotencyStore(),
        )
    )
    return buyer, service


@pytest.mark.asyncio
async def test_complete_adapts_matching_pending_conflict_and_persists_reply(
    started_app: Any,
    settings: Any,
) -> None:
    email = "complete-pending@example.com"
    runtime = LazyConflictRuntime()
    buyer, service = await _service_and_buyer(started_app, settings, email=email, runtime=runtime)
    thread_id = f"u{buyer.id}:feishu"
    runtime.error = ConflictError(
        "该会话存在待审批的挂起操作，请先处理审批",
        details={
            "thread_id": thread_id,
            "interrupts": [{"node": "tools", "value": {"approval_id": 7}}],
        },
    )

    reply = await service.complete(
        buyer,
        thread_id=thread_id,
        message="审批没完成，我继续问一句",
    )

    assert reply == PENDING_APPROVAL_REPLY
    assert runtime.calls == 1
    async with started_app.state.container.database.session() as session:
        records = list(
            (
                await session.execute(
                    select(ChatRecord)
                    .where(ChatRecord.thread_id == thread_id)
                    .order_by(ChatRecord.id)
                )
            )
            .scalars()
            .all()
        )
    assert [record.role for record in records] == ["user", "assistant"]
    assert records[0].content == "审批没完成，我继续问一句"
    assert records[1].content == reply


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "details_kind",
    [
        "different_thread",
        "empty_interrupts",
        "missing_interrupts",
        "non_list_interrupts",
        "empty_details",
    ],
)
async def test_complete_does_not_swallow_non_pending_conflicts(
    started_app: Any,
    settings: Any,
    details_kind: str,
) -> None:
    email = f"complete-{details_kind}@example.com"
    runtime = LazyConflictRuntime()
    buyer, service = await _service_and_buyer(started_app, settings, email=email, runtime=runtime)
    thread_id = f"u{buyer.id}:feishu"
    if details_kind == "different_thread":
        details: dict[str, Any] = {
            "thread_id": f"{thread_id}:other",
            "interrupts": [{"node": "tools"}],
        }
    elif details_kind == "empty_interrupts":
        details = {"thread_id": thread_id, "interrupts": []}
    elif details_kind == "missing_interrupts":
        details = {"thread_id": thread_id}
    elif details_kind == "non_list_interrupts":
        details = {"thread_id": thread_id, "interrupts": "not-a-runtime-payload"}
    else:
        details = {}

    conflict = ConflictError("another conflict", details=details)
    runtime.error = conflict
    message = "这条消息不应得到被吞掉的降级回复"

    with pytest.raises(ConflictError) as excinfo:
        await service.complete(buyer, thread_id=thread_id, message=message)

    assert excinfo.value is conflict
    assert runtime.calls == 1
    async with started_app.state.container.database.session() as session:
        records = list(
            (
                await session.execute(
                    select(ChatRecord)
                    .where(ChatRecord.thread_id == thread_id)
                    .order_by(ChatRecord.id)
                )
            )
            .scalars()
            .all()
        )
    assert [(record.role, record.content) for record in records] == [("user", message)]
