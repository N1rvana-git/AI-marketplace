"""LangGraph runtime: interrupt on high-value orders, then resume.

The model is a scripted double, so the test exercises the real graph, the real
``interrupt()`` primitive, the real approval table and the real purchase service
without any network call.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from src.app.modules.chat import approvals
from src.app.modules.chat.runtime_langgraph import LangGraphAgentRuntime
from src.app.modules.chat.tools import ToolDeps
from src.app.modules.users import repository as users_repository
from tests.conftest import create_listing


class ScriptedModel:
    """Returns predefined AIMessages; optionally records the tool schemas."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.bound_tools: list[Any] | None = None

    def bind_tools(self, tools: list[Any]) -> ScriptedModel:
        self.bound_tools = tools
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[index]


def _tool_call_message(item_id: int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "create_order",
                "args": {"item_id": item_id, "address": "上海市浦东新区测试路 1 号", "quantity": 1},
                "id": "call_order_1",
            }
        ],
    )


async def _runtime(started_app, settings, responses: list[AIMessage]) -> LangGraphAgentRuntime:
    container = started_app.state.container
    deps = ToolDeps(
        settings=settings,
        database=container.database,
        embeddings=None,
        vision=None,
        dispatcher=None,
    )
    model = ScriptedModel(responses)
    return LangGraphAgentRuntime(
        settings=settings,
        model=model,
        deps=deps,
        checkpointer=InMemorySaver(),
        max_steps=4,
    )


@pytest.mark.asyncio
async def test_high_value_order_interrupts_and_resume_completes(
    client: Any, started_app: Any, settings: Any, auth_headers: dict[str, str]
) -> None:
    from tests.conftest import register_and_login

    await register_and_login(client, email="graph-buyer@example.com")
    listing = await create_listing(client, auth_headers, price=1500.0, inventory=2)

    async with started_app.state.container.database.session() as session:
        buyer = await users_repository.get_by_email(session, "graph-buyer@example.com")
        assert buyer is not None
        buyer_id = buyer.id
        buyer_name = buyer.username

    runtime = await _runtime(
        started_app,
        settings,
        [_tool_call_message(listing["id"]), AIMessage(content="订单已创建，感谢老板！")],
    )
    thread_id = f"u{buyer_id}:graph"
    events = [
        event
        async for event in runtime.run(
            user_id=buyer_id,
            user_name=buyer_name,
            thread_id=thread_id,
            messages=[
                {"role": "system", "content": "you are a sales agent"},
                {"role": "user", "content": "我要买这台相机"},
            ],
            cancel_event=asyncio.Event(),
        )
    ]
    event_types = [event.type for event in events]
    assert "interrupt_required" in event_types
    interrupt = next(event for event in events if event.type == "interrupt_required")
    assert interrupt.data["approval_id"] > 0
    assert interrupt.data["payload"]["amount"] == 1500.0

    async with started_app.state.container.database.session() as session:
        pending = await approvals.list_pending(session, thread_id, user_id=buyer_id)
        assert len(pending) == 1
        decision = await approvals.decide(
            session,
            approval_id=pending[0].id,
            approve=True,
            actor=buyer,
            comment="批准",
            settings=settings,
            dispatcher=None,
        )
    assert decision.order_id is not None

    resume_events = [
        event
        async for event in runtime.resume(
            thread_id=thread_id,
            decision={"approved": True, "order_id": decision.order_id},
        )
    ]
    assert any(event.type == "done" for event in resume_events)
    text = "".join(
        str(event.data.get("text", "")) for event in resume_events if event.type == "token"
    )
    assert "感谢老板" in text

    # Inventory was decremented exactly once by the approval service.
    item = await client.get(f"/items/{listing['id']}")
    assert item.json()["inventory"] == 1

    # Re-entering the tools node on resume must not create a second pending
    # approval (the "ghost card" regression): the decided row is the only one.
    async with started_app.state.container.database.session() as session:
        rows = await approvals.get_for_thread(session, thread_id, user_id=buyer_id)
    assert [row.status for row in rows] == [approvals.APPROVAL_APPROVED]


@pytest.mark.asyncio
async def test_rejected_approval_resumes_without_order(
    client: Any, started_app: Any, settings: Any, auth_headers: dict[str, str]
) -> None:
    from tests.conftest import register_and_login

    await register_and_login(client, email="graph-reject@example.com")
    listing = await create_listing(client, auth_headers, price=2000.0, inventory=2)

    async with started_app.state.container.database.session() as session:
        buyer = await users_repository.get_by_email(session, "graph-reject@example.com")
        assert buyer is not None
        buyer_id = buyer.id
        buyer_name = buyer.username

    runtime = await _runtime(
        started_app,
        settings,
        [_tool_call_message(listing["id"]), AIMessage(content="好的，已为您取消。")],
    )
    thread_id = f"u{buyer_id}:graph-reject"
    _ = [
        event
        async for event in runtime.run(
            user_id=buyer_id,
            user_name=buyer_name,
            thread_id=thread_id,
            messages=[{"role": "user", "content": "帮我下单"}],
            cancel_event=asyncio.Event(),
        )
    ]

    async with started_app.state.container.database.session() as session:
        pending = await approvals.list_pending(session, thread_id, user_id=buyer_id)
        decision = await approvals.decide(
            session,
            approval_id=pending[0].id,
            approve=False,
            actor=buyer,
            comment="不批",
            settings=settings,
            dispatcher=None,
        )
    assert decision.order_id is None

    resume_events = [
        event
        async for event in runtime.resume(
            thread_id=thread_id, decision={"approved": False, "order_id": None}
        )
    ]
    text = "".join(
        str(event.data.get("text", "")) for event in resume_events if event.type == "token"
    )
    assert "取消" in text
    item = await client.get(f"/items/{listing['id']}")
    assert item.json()["inventory"] == 2


@pytest.mark.asyncio
async def test_new_message_while_interrupted_is_rejected(
    client: Any, started_app: Any, settings: Any, auth_headers: dict[str, str]
) -> None:
    from tests.conftest import register_and_login

    await register_and_login(client, email="graph-busy@example.com")
    listing = await create_listing(client, auth_headers, price=1500.0)

    async with started_app.state.container.database.session() as session:
        buyer = await users_repository.get_by_email(session, "graph-busy@example.com")
        assert buyer is not None
        buyer_id = buyer.id

    runtime = await _runtime(
        started_app, settings, [_tool_call_message(listing["id"]), AIMessage(content="ok")]
    )
    thread_id = f"u{buyer_id}:graph-busy"
    _ = [
        event
        async for event in runtime.run(
            user_id=buyer_id,
            user_name="buyer",
            thread_id=thread_id,
            messages=[{"role": "user", "content": "下单"}],
            cancel_event=asyncio.Event(),
        )
    ]

    from src.app.core.exceptions import ConflictError

    with pytest.raises(ConflictError):
        _ = [
            event
            async for event in runtime.run(
                user_id=buyer_id,
                user_name="buyer",
                thread_id=thread_id,
                messages=[{"role": "user", "content": "还在吗"}],
                cancel_event=asyncio.Event(),
            )
        ]


@pytest.mark.asyncio
async def test_chat_service_complete_adapts_pending_approval_conflict(
    started_app: Any,
    settings: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Feishu's non-streaming completion degrades a real pending interrupt.

    The first turn runs the real graph/tool/approval path and leaves a pending
    row.  The second turn must return and persist a readable notice without
    invoking the model, while all purchase state and the runtime conflict
    contract remain untouched.
    """

    import logging

    from sqlalchemy import func, select
    from src.app.core.idempotency import InMemoryIdempotencyStore
    from src.app.modules.chat.models import (
        APPROVAL_PENDING,
        AgentApproval,
        ChatRecord,
    )
    from src.app.modules.chat.service import ChatDeps, ChatService
    from src.app.modules.chat.stream import InMemoryStreamBuffer, ThreadLockManager
    from src.app.modules.items.models import ItemModel
    from src.app.modules.orders.models import OrderModel
    from src.app.modules.users.models import UserModel

    container = started_app.state.container
    async with container.database.session() as session:
        seller = UserModel(
            email="graph-pending-seller@example.com",
            username="graph-pending-seller",
            hashed_password="x",
        )
        session.add(seller)
        await session.flush()
        buyer = UserModel(
            email="graph-pending-buyer@example.com",
            username="graph-pending-buyer",
            hashed_password="x",
        )
        session.add(buyer)
        await session.flush()
        item = ItemModel(
            name="高价测试相机",
            price=1500.0,
            inventory=2,
            owner_id=seller.id,
        )
        session.add(item)
        await session.commit()
        await session.refresh(buyer)
        await session.refresh(item)
        buyer_id = buyer.id
        listing_id = item.id

    runtime = await _runtime(
        started_app,
        settings,
        [
            _tool_call_message(listing_id),
            AIMessage(content="这条后续回复不应被调用。"),
        ],
    )
    assert isinstance(runtime.model, ScriptedModel)
    model = runtime.model
    service = ChatService(
        deps=ChatDeps(
            settings=settings,
            database=container.database,
            runtime=runtime,
            buffer=InMemoryStreamBuffer(),
            locks=ThreadLockManager(redis_manager=None),
            idempotency=InMemoryIdempotencyStore(),
        )
    )
    thread_id = f"u{buyer_id}:feishu"

    first_reply = await service.complete(
        buyer,
        thread_id=thread_id,
        message="帮我下单这台相机，地址是上海市浦东新区测试路 1 号",
    )
    assert "人工审核" in first_reply
    assert model.calls == 1

    async with container.database.session() as session:
        pending_before = await approvals.list_pending(session, thread_id, user_id=buyer_id)
        approval_rows_before = list(
            (
                await session.execute(
                    select(AgentApproval)
                    .where(AgentApproval.thread_id == thread_id)
                    .order_by(AgentApproval.id)
                )
            )
            .scalars()
            .all()
        )
        approval_snapshot_before = [
            (
                row.id,
                row.status,
                row.payload,
                row.expires_at,
                row.resolved_order_id,
                row.decided_at,
            )
            for row in approval_rows_before
        ]
        order_count_before = await session.scalar(select(func.count()).select_from(OrderModel))
        item_before = await session.get(ItemModel, listing_id)
        assert len(pending_before) == 1
        assert pending_before[0].status == APPROVAL_PENDING
        assert order_count_before == 0
        assert item_before is not None
        assert item_before.inventory == 2

    second_message = "审批还没处理，我现在还能问别的吗？"
    with caplog.at_level(logging.INFO, logger="src.app.modules.chat.service"):
        second_reply = await service.complete(
            buyer,
            thread_id=thread_id,
            message=second_message,
        )

    assert "待处理" in second_reply
    assert "审批" in second_reply
    assert second_reply != first_reply
    assert model.calls == 1

    async with container.database.session() as session:
        pending_after = await approvals.list_pending(session, thread_id, user_id=buyer_id)
        approval_rows_after = list(
            (
                await session.execute(
                    select(AgentApproval)
                    .where(AgentApproval.thread_id == thread_id)
                    .order_by(AgentApproval.id)
                )
            )
            .scalars()
            .all()
        )
        approval_snapshot_after = [
            (
                row.id,
                row.status,
                row.payload,
                row.expires_at,
                row.resolved_order_id,
                row.decided_at,
            )
            for row in approval_rows_after
        ]
        order_count_after = await session.scalar(select(func.count()).select_from(OrderModel))
        item_after = await session.get(ItemModel, listing_id)
        chat_records = list(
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

        assert len(pending_after) == 1
        assert pending_after[0].id == pending_before[0].id
        assert approval_snapshot_after == approval_snapshot_before
        assert order_count_after == 0
        assert item_after is not None
        assert item_after.inventory == 2

    assert [record.role for record in chat_records] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert chat_records[0].content.startswith("帮我下单这台相机")
    assert chat_records[1].content == first_reply
    assert chat_records[2].content == second_message
    assert chat_records[3].content == second_reply

    adapted_logs = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "chat_complete_pending_approval_adapted"
    ]
    assert len(adapted_logs) == 1
    assert adapted_logs[0].levelname == "INFO"
    assert adapted_logs[0].exc_info is None
    assert getattr(adapted_logs[0], "thread_id", None) == thread_id
    assert getattr(adapted_logs[0], "interrupt_count", None) == 1


@pytest.mark.asyncio
async def test_chat_service_resume_continues_the_graph(
    client: Any, started_app: Any, settings: Any, auth_headers: dict[str, str]
) -> None:
    """The HTTP-layer service (ChatService.resume) must also drive the graph."""

    from src.app.core.idempotency import InMemoryIdempotencyStore
    from src.app.modules.chat.service import ChatDeps, ChatService
    from src.app.modules.chat.stream import InMemoryStreamBuffer, ThreadLockManager
    from tests.conftest import register_and_login

    buyer_headers = await register_and_login(client, email="graph-service@example.com")
    listing = await create_listing(client, auth_headers, price=1500.0, inventory=2)

    async with started_app.state.container.database.session() as session:
        buyer = await users_repository.get_by_email(session, "graph-service@example.com")
        assert buyer is not None
        buyer_id = buyer.id
        buyer_name = buyer.username

    runtime = await _runtime(
        started_app,
        settings,
        [_tool_call_message(listing["id"]), AIMessage(content="好的老板，订单已处理完成！")],
    )
    thread_id = f"u{buyer_id}:graph-service"
    _ = [
        event
        async for event in runtime.run(
            user_id=buyer_id,
            user_name=buyer_name,
            thread_id=thread_id,
            messages=[{"role": "user", "content": "下单"}],
            cancel_event=asyncio.Event(),
        )
    ]

    service = ChatService(
        deps=ChatDeps(
            settings=settings,
            database=started_app.state.container.database,
            runtime=runtime,
            buffer=InMemoryStreamBuffer(),
            locks=ThreadLockManager(redis_manager=None),
            idempotency=InMemoryIdempotencyStore(),
        )
    )
    result = await service.resume(buyer, thread_id, approved=True, comment="同意")
    assert result["status"] == "approved"
    assert result["order_id"] is not None

    history = await client.get(
        "/items/ai/history", params={"thread_id": thread_id}, headers=buyer_headers
    )
    contents = [record["content"] for record in history.json()]
    assert any("订单已处理完成" in content for content in contents)


@pytest.mark.asyncio
async def test_tool_events_match_the_native_contract(
    client: Any, started_app: Any, settings: Any, auth_headers: dict[str, str]
) -> None:
    import json

    from tests.conftest import register_and_login

    await register_and_login(client, email="graph-events@example.com")
    # Below AGENT_APPROVAL_THRESHOLD, so the tool executes without interrupt().
    listing = await create_listing(client, auth_headers, price=50.0, inventory=2)

    async with started_app.state.container.database.session() as session:
        buyer = await users_repository.get_by_email(session, "graph-events@example.com")
        assert buyer is not None
        buyer_id = buyer.id

    runtime = await _runtime(
        started_app, settings, [_tool_call_message(listing["id"]), AIMessage(content="已完成")]
    )
    events = [
        event
        async for event in runtime.run(
            user_id=buyer_id,
            user_name=buyer.username,
            thread_id=f"u{buyer_id}:graph-events",
            messages=[{"role": "user", "content": "下单"}],
            cancel_event=asyncio.Event(),
        )
    ]
    types = [event.type for event in events]
    assert "tool_start" in types and "tool_end" in types
    assert types.index("tool_start") < types.index("tool_end")

    start = next(event for event in events if event.type == "tool_start")
    assert start.data["name"] == "create_order"
    assert json.loads(start.data["arguments"])["item_id"] == listing["id"]
    end = next(event for event in events if event.type == "tool_end")
    assert end.data == {"name": "create_order", "ok": True}


@pytest.mark.asyncio
async def test_checkpoint_history_and_rollback(
    client: Any, started_app: Any, settings: Any, auth_headers: dict[str, str]
) -> None:
    from tests.conftest import register_and_login

    await register_and_login(client, email="graph-time@example.com")
    listing = await create_listing(client, auth_headers, price=50.0, inventory=2)

    async with started_app.state.container.database.session() as session:
        buyer = await users_repository.get_by_email(session, "graph-time@example.com")
        assert buyer is not None
        buyer_id = buyer.id

    runtime = await _runtime(
        started_app, settings, [_tool_call_message(listing["id"]), AIMessage(content="已完成")]
    )
    thread_id = f"u{buyer_id}:graph-time"
    _ = [
        event
        async for event in runtime.run(
            user_id=buyer_id,
            user_name=buyer.username,
            thread_id=thread_id,
            messages=[{"role": "user", "content": "下单"}],
            cancel_event=asyncio.Event(),
        )
    ]

    snapshots = await runtime.history(thread_id=thread_id, limit=20)
    assert snapshots
    assert all(item["checkpoint_id"] for item in snapshots)

    target = min(snapshots, key=lambda item: int(item["message_count"]))
    result = await runtime.rollback(thread_id=thread_id, checkpoint_id=str(target["checkpoint_id"]))
    assert result["restored"] is True

    state = await runtime.graph.aget_state({"configurable": {"thread_id": thread_id}})
    assert len(state.values.get("messages", [])) == int(target["message_count"])


@pytest.mark.asyncio
async def test_search_items_empty_result_gets_reflection_in_langgraph(
    started_app: Any, settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    async def empty_tool(_name: str, _args: dict[str, Any], _ctx: Any) -> str:
        return json.dumps({"status": "empty", "results": []})

    monkeypatch.setattr("src.app.modules.chat.runtime_langgraph.execute_tool", empty_tool)

    async with started_app.state.container.database.session() as session:
        buyer = await users_repository.get_by_email(session, "graph-events@example.com")
        if buyer is None:
            from src.app.modules.users.models import UserModel

            buyer = UserModel(
                email="graph-events@example.com",
                username="graph-events",
                age=18,
                hashed_password="x",
                role="user",
            )
            session.add(buyer)
            await session.commit()
            await session.refresh(buyer)

    runtime = await _runtime(
        started_app,
        settings,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_items",
                        "args": {"query": "显示器", "max_price": 2000},
                        "id": "call_search_1",
                    }
                ],
            ),
            AIMessage(content="我帮您放宽预算再找找"),
        ],
    )
    thread_id = f"u{buyer.id}:graph-reflection"
    events = [
        event
        async for event in runtime.run(
            user_id=buyer.id,
            user_name=buyer.username,
            thread_id=thread_id,
            messages=[{"role": "user", "content": "预算 2000 想买显示器"}],
            cancel_event=asyncio.Event(),
        )
    ]
    assert events[0].type == "intent"
    assert events[0].data["intent"] == "shopping_search"
    assert any(event.type == "tool_start" for event in events)
    assert any(event.type == "tool_end" for event in events)

    state = await runtime.graph.aget_state({"configurable": {"thread_id": thread_id}})
    assert state.values["reflections"] == {"search_items": 1}
    tool_messages = [
        message for message in state.values["messages"] if getattr(message, "type", "") == "tool"
    ]
    payload = json.loads(tool_messages[0].content)
    assert "放宽价格上下限" in payload["reflection_hint"]


@pytest.mark.asyncio
async def test_langgraph_parses_dsml_tool_call_from_content(
    started_app: Any, settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    captured: dict[str, Any] = {}

    async def fake_tool(name: str, args: dict[str, Any], _ctx: Any) -> str:
        captured["name"] = name
        captured["args"] = args
        return json.dumps({"status": "ok", "results": []})

    monkeypatch.setattr("src.app.modules.chat.runtime_langgraph.execute_tool", fake_tool)

    dsml = (
        '<｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name="search_items"> '
        '<｜｜DSML｜｜ parameter name="query" string="true">通用型键盘</｜｜DSML｜｜ parameter> '
        '<｜｜DSML｜｜ parameter name="category" string="true">键盘</｜｜DSML｜｜ parameter> '
        "</｜｜DSML｜｜ invoke> </｜｜DSML｜｜ calls>"
    )
    runtime = await _runtime(
        started_app,
        settings,
        [AIMessage(content=dsml), AIMessage(content="为您找到键盘")],
    )
    events = [
        event
        async for event in runtime.run(
            user_id=1,
            user_name="buyer",
            thread_id="u1:graph-dsml",
            messages=[{"role": "user", "content": "想买键盘"}],
            cancel_event=asyncio.Event(),
        )
    ]

    starts = [event for event in events if event.type == "tool_start"]
    assert len(starts) == 1
    assert starts[0].data["name"] == "search_items"
    assert json.loads(starts[0].data["arguments"]) == {
        "query": "通用型键盘",
        "category": "键盘",
    }
    text = "".join(str(event.data.get("text", "")) for event in events if event.type == "token")
    assert "DSML" not in text
    assert "为您找到键盘" in text


@pytest.mark.asyncio
async def test_container_selects_langgraph_runtime_when_configured(settings: Any) -> None:
    from src.app.main import create_app

    app = create_app(settings.model_copy(update={"AGENT_RUNTIME": "langgraph"}))
    async with app.router.lifespan_context(app):
        runtime = app.state.container.runtime
        assert type(runtime).__name__ == "LangGraphAgentRuntime"
