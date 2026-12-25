"""Task queue: eager fallback, stream dispatcher and worker retry/dead-letter."""

from __future__ import annotations

import asyncio
import gc
import json
from collections.abc import Callable
from typing import Any

import pytest
from src.app.core.config import Settings
from src.app.core.tasks import (
    InProcessDispatcher,
    RedisStreamDispatcher,
    TaskSpec,
    TaskWorker,
)


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "ENVIRONMENT": "test",
        "SECRET_KEY": "x" * 48,
        "DATABASE_URL": "sqlite+aiosqlite:///:memory:",
        "TASKS_EAGER": "true",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def _spec(func: Any, *, attempts: int = 3, backoff: float = 0.0) -> TaskSpec:
    return TaskSpec(name="demo.task", func=func, max_attempts=attempts, backoff_seconds=backoff)


async def _yield_until(predicate: Callable[[], bool]) -> None:
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("worker did not reach the expected state")


@pytest.mark.asyncio
async def test_in_process_dispatcher_runs_and_ignores_unknown() -> None:
    calls: list[str] = []

    async def demo(value: str) -> None:
        calls.append(value)

    dispatcher = InProcessDispatcher(_settings(), registry={"demo": _spec(demo)})
    assert await dispatcher.enqueue("missing") is None
    job_id = await dispatcher.enqueue("demo", value="ok")
    assert job_id
    await dispatcher.drain()
    assert calls == ["ok"]

    await dispatcher.aclose()
    assert await dispatcher.enqueue("demo", value="late") is None


@pytest.mark.asyncio
async def test_in_process_dispatcher_catches_task_errors() -> None:
    async def boom() -> None:
        raise RuntimeError("task boom")

    dispatcher = InProcessDispatcher(_settings(), registry={"boom": _spec(boom)})
    await dispatcher.enqueue("boom")
    await dispatcher.drain()


class FakeClient:
    def __init__(
        self, *, batches: list[Any] | None = None, events: list[str] | None = None
    ) -> None:
        self.batches = batches or []
        self.acked: list[Any] = []
        self.added: list[tuple[str, dict[str, Any]]] = []
        self.group_error: Exception | None = None
        self.events = events if events is not None else []
        self.xread_calls = 0
        self.xautoclaim_calls: list[dict[str, Any]] = []
        self.claim_results: list[Any] = []
        self.xautoclaim_error: Exception | None = None
        self.xadd_error: Exception | None = None
        self.xadd_gate: asyncio.Event | None = None
        self.xadd_started = asyncio.Event()

    async def xgroup_create(self, *args: object, **kwargs: object) -> None:
        if self.group_error is not None:
            raise self.group_error

    async def xreadgroup(self, *args: object, **kwargs: object) -> list[Any]:
        self.xread_calls += 1
        self.events.append("xreadgroup")
        if self.batches:
            return self.batches.pop(0)
        # Yield so the stop event can be set; a real Redis BLOCK would sleep too.
        await asyncio.sleep(0.01)
        return []

    async def xautoclaim(
        self,
        stream: str,
        group: str,
        consumer: str,
        min_idle_time: int,
        start_id: str = "0-0",
        count: int | None = None,
    ) -> list[Any]:
        self.events.append(f"xautoclaim:{start_id}")
        self.xautoclaim_calls.append(
            {
                "stream": stream,
                "group": group,
                "consumer": consumer,
                "min_idle_time": min_idle_time,
                "start_id": start_id,
                "count": count,
            }
        )
        if self.xautoclaim_error is not None:
            raise self.xautoclaim_error
        if self.claim_results:
            return self.claim_results.pop(0)
        return ["0-0", [], []]

    async def xack(self, stream: str, group: str, message_id: Any) -> None:
        self.events.append(f"xack:{message_id}")
        self.acked.append(message_id)

    async def xadd(self, stream: str, fields: dict[str, Any], **kwargs: object) -> str:
        self.events.append(f"xadd:{stream}")
        if self.xadd_gate is not None:
            self.xadd_started.set()
            await self.xadd_gate.wait()
        if self.xadd_error is not None:
            raise self.xadd_error
        self.added.append((stream, fields))
        return "1-0"


@pytest.mark.asyncio
async def test_redis_dispatcher_falls_back_on_missing_client_and_xadd_error() -> None:
    async def demo() -> None:
        return None

    class NoClient:
        client = None
        blocking_client = None

    fallback = InProcessDispatcher(_settings(), registry={"demo": _spec(demo)})
    dispatcher = RedisStreamDispatcher(_settings(), NoClient(), fallback=fallback)
    assert await dispatcher.enqueue("demo") is not None
    await dispatcher.drain()
    await dispatcher.aclose()

    class BrokenClient:
        client = type("C", (), {"xadd": staticmethod(lambda *a, **k: _raise())})()

    dispatcher2 = RedisStreamDispatcher(_settings(), BrokenClient(), fallback=None)
    assert await dispatcher2.enqueue("demo") is None


async def _raise() -> None:
    raise RuntimeError("xadd down")


@pytest.mark.asyncio
async def test_worker_acks_success_and_unknown_tasks() -> None:
    ran: list[int] = []

    async def demo(value: int) -> None:
        ran.append(value)

    worker = TaskWorker(_settings(), redis_manager=None, registry={"demo": _spec(demo)})
    client = FakeClient()
    worker._client_override = client

    await worker._handle(
        client, "1-0", {"name": "demo", "kwargs": json.dumps({"value": 7})}, worker.registry
    )
    assert ran == [7]
    assert client.acked == ["1-0"]

    await worker._handle(client, "2-0", {"name": "missing"}, worker.registry)
    assert client.acked == ["1-0", "2-0"]


@pytest.mark.asyncio
async def test_worker_retries_then_dead_letters(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom() -> None:
        raise RuntimeError("boom")

    worker = TaskWorker(_settings(), redis_manager=None, registry={"demo": _spec(boom, attempts=2)})
    client = FakeClient()
    worker._client_override = client

    await worker._handle(client, "1-0", {"name": "demo", "attempt": "0"}, worker.registry)
    assert client.acked == []
    await worker._wait_for_retries()
    assert client.added[0][0] == worker.settings.TASKS_STREAM
    assert client.added[0][1]["attempt"] == "1"
    assert client.acked == ["1-0"]
    assert not worker._retry_tasks
    assert not worker._retry_message_ids

    await worker._handle(client, "2-0", {"name": "demo", "attempt": "1"}, worker.registry)
    assert client.added[1][0] == f"{worker.settings.TASKS_STREAM}:dead"
    assert client.added[1][1]["error"] == "boom"
    assert client.acked == ["1-0", "2-0"]


@pytest.mark.asyncio
async def test_worker_run_loop_and_group_errors() -> None:
    async def demo() -> None:
        return None

    worker = TaskWorker(_settings(), redis_manager=None, registry={"demo": _spec(demo)})
    client = FakeClient(batches=[[("tasks", [("1-0", {"name": "demo", "kwargs": "{}"})])]])
    worker._client_override = client
    stop = asyncio.Event()

    async def stopper() -> None:
        await asyncio.sleep(0.01)
        stop.set()

    await asyncio.gather(worker.run(stop), stopper())
    assert client.acked == ["1-0"]

    busy = FakeClient()
    busy.group_error = RuntimeError("BUSYGROUP consumer group exists")
    worker2 = TaskWorker(_settings(), redis_manager=None, registry={"demo": _spec(demo)})
    worker2._client_override = busy
    await worker2._ensure_group()

    broken = FakeClient()
    broken.group_error = RuntimeError("other failure")
    worker3 = TaskWorker(_settings(), redis_manager=None, registry={"demo": _spec(demo)})
    worker3._client_override = broken
    with pytest.raises(RuntimeError, match="other failure"):
        await worker3._ensure_group()


@pytest.mark.asyncio
async def test_worker_backoff_does_not_block_main_loop() -> None:
    ordered: list[str] = []

    async def flaky() -> None:
        ordered.append("flaky")
        raise RuntimeError("try again later")

    async def healthy() -> None:
        ordered.append("healthy")

    registry = {
        "flaky": TaskSpec(name="flaky", func=flaky, max_attempts=3, backoff_seconds=0.05),
        "healthy": TaskSpec(name="healthy", func=healthy, max_attempts=3, backoff_seconds=0.0),
    }
    worker = TaskWorker(_settings(), redis_manager=None, registry=registry)
    client = FakeClient(
        batches=[
            [("tasks", [("1-0", {"name": "flaky", "attempt": "0"})])],
            [("tasks", [("2-0", {"name": "healthy", "attempt": "0"})])],
        ],
        events=ordered,
    )
    worker._client_override = client
    stop = asyncio.Event()
    run_task = asyncio.create_task(worker.run(stop))
    try:
        await _yield_until(lambda: client.acked == ["2-0"])
        assert ordered.index("flaky") < ordered.index("healthy")
        # The healthy task completed while the failed task was still backing off:
        # its retry has not been XADDed yet.
        assert not any(event.startswith("xadd:") for event in ordered)
        assert client.added == []

        await worker._wait_for_retries()
        assert client.added == [(worker.settings.TASKS_STREAM, {"name": "flaky", "attempt": "1"})]
        assert client.acked == ["2-0", "1-0"]
        retry_xadd = f"xadd:{worker.settings.TASKS_STREAM}"
        assert ordered.index("healthy") < ordered.index(retry_xadd)
        assert ordered.index(retry_xadd) < ordered.index("xack:1-0")
        assert not worker._retry_tasks
        assert not worker._retry_message_ids

        stop.set()
        await asyncio.wait_for(run_task, timeout=1.0)
    finally:
        if not run_task.done():
            run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_worker_acks_original_only_after_retry_xadd_succeeds() -> None:
    async def boom() -> None:
        raise RuntimeError("boom")

    registry = {"demo": TaskSpec(name="demo", func=boom, max_attempts=3, backoff_seconds=0.0)}
    worker = TaskWorker(_settings(), redis_manager=None, registry=registry)
    client = FakeClient()
    gate = asyncio.Event()
    client.xadd_gate = gate
    worker._client_override = client

    handle_task = asyncio.create_task(
        worker._handle(client, "1-0", {"name": "demo", "attempt": "0"}, worker.registry)
    )
    try:
        await asyncio.wait_for(client.xadd_started.wait(), timeout=1.0)
        assert client.acked == []
        assert client.added == []
        assert "1-0" in worker._retry_message_ids
        assert len(worker._retry_tasks) == 1

        gate.set()
        await handle_task
        await worker._wait_for_retries()
    finally:
        gate.set()
        await asyncio.gather(handle_task, return_exceptions=True)
    assert client.added == [(worker.settings.TASKS_STREAM, {"name": "demo", "attempt": "1"})]
    assert client.acked == ["1-0"]
    retry_xadd = f"xadd:{worker.settings.TASKS_STREAM}"
    assert client.events.index(retry_xadd) < client.events.index("xack:1-0")
    assert not worker._retry_tasks
    assert not worker._retry_message_ids


@pytest.mark.asyncio
async def test_worker_retry_enqueue_failure_leaves_original_pending() -> None:
    async def boom() -> None:
        raise RuntimeError("boom")

    registry = {"demo": TaskSpec(name="demo", func=boom, max_attempts=3, backoff_seconds=0.0)}
    worker = TaskWorker(_settings(), redis_manager=None, registry=registry)
    client = FakeClient()
    client.xadd_error = ConnectionError("retry xadd down")
    worker._client_override = client

    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    try:
        await worker._handle(client, "1-0", {"name": "demo", "attempt": "0"}, worker.registry)
        await worker._wait_for_retries()
        await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert client.added == []
    assert client.acked == []
    assert not worker._retry_tasks
    assert not worker._retry_message_ids
    assert unhandled == []


@pytest.mark.asyncio
async def test_worker_stop_cancels_delayed_retry_without_ack() -> None:
    async def boom() -> None:
        raise RuntimeError("boom")

    registry = {"demo": TaskSpec(name="demo", func=boom, max_attempts=3, backoff_seconds=30.0)}
    worker = TaskWorker(_settings(), redis_manager=None, registry=registry)
    client = FakeClient(
        batches=[[("tasks", [("1-0", {"name": "demo", "attempt": "0"})])]],
    )
    worker._client_override = client
    stop = asyncio.Event()
    run_task = asyncio.create_task(worker.run(stop))
    try:
        await _yield_until(lambda: "1-0" in worker._retry_message_ids)
        assert client.acked == []
        stop.set()
        await asyncio.wait_for(run_task, timeout=1.0)
    finally:
        if not run_task.done():
            run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)

    assert client.added == []
    assert client.acked == []
    assert not worker._retry_tasks
    assert not worker._retry_message_ids


@pytest.mark.asyncio
async def test_worker_xautoclaim_paginates_bytes_and_acks_reclaimed_messages() -> None:
    ran: list[int] = []
    stop = asyncio.Event()

    async def demo(value: int) -> None:
        ran.append(value)
        if len(ran) == 2:
            stop.set()

    settings = _settings(TASKS_VISIBILITY_TIMEOUT_MS=1234)
    registry = {"demo": _spec(demo)}
    worker = TaskWorker(settings, redis_manager=None, registry=registry)
    client = FakeClient()
    client.claim_results = [
        [
            b"12-0",
            [
                (
                    b"10-0",
                    {
                        b"name": b"demo",
                        b"kwargs": b'{"value": 1}',
                        b"attempt": b"0",
                    },
                )
            ],
            [b"9-0"],
        ],
        ["0-0", [("11-0", {"name": "demo", "kwargs": json.dumps({"value": 2})})], []],
    ]
    worker._client_override = client

    await asyncio.wait_for(worker.run(stop), timeout=1.0)
    assert ran == [1, 2]
    assert client.acked == [b"10-0", "11-0"]
    assert client.xread_calls == 0
    assert len(client.xautoclaim_calls) == 2
    for call in client.xautoclaim_calls:
        assert call["stream"] == settings.TASKS_STREAM
        assert call["group"] == settings.TASKS_GROUP
        assert call["consumer"] == worker.consumer_name
        assert call["min_idle_time"] == settings.TASKS_VISIBILITY_TIMEOUT_MS
        assert call["count"] == 10
    assert [call["start_id"] for call in client.xautoclaim_calls] == ["0-0", "12-0"]


@pytest.mark.asyncio
async def test_worker_xautoclaim_error_does_not_stop_normal_consumption() -> None:
    ran: list[int] = []
    stop = asyncio.Event()

    async def demo(value: int) -> None:
        ran.append(value)
        stop.set()

    registry = {"demo": _spec(demo)}
    worker = TaskWorker(_settings(), redis_manager=None, registry=registry)
    client = FakeClient(
        batches=[
            [
                (
                    "tasks",
                    [("1-0", {"name": "demo", "kwargs": json.dumps({"value": 7})})],
                )
            ]
        ]
    )
    client.xautoclaim_error = ConnectionError("xautoclaim unavailable")
    worker._client_override = client

    await asyncio.wait_for(worker.run(stop), timeout=1.0)
    assert ran == [7]
    assert client.acked == ["1-0"]
    assert len(client.xautoclaim_calls) >= 1
    assert client.xread_calls == 1


@pytest.mark.asyncio
async def test_worker_xautoclaim_skips_its_own_delayed_retry() -> None:
    failing_calls = 0
    healthy_calls = 0
    stop = asyncio.Event()

    async def failing() -> None:
        nonlocal failing_calls
        failing_calls += 1
        raise RuntimeError("still failing")

    async def healthy() -> None:
        nonlocal healthy_calls
        healthy_calls += 1
        stop.set()

    registry = {
        "failing": TaskSpec(name="failing", func=failing, max_attempts=3, backoff_seconds=30.0),
        "healthy": TaskSpec(name="healthy", func=healthy, max_attempts=3, backoff_seconds=0.0),
    }
    worker = TaskWorker(_settings(), redis_manager=None, registry=registry)
    client = FakeClient(
        batches=[
            [("tasks", [("9-0", {"name": "failing", "attempt": "0"})])],
            [("tasks", [("10-0", {"name": "healthy", "attempt": "0"})])],
        ]
    )
    client.claim_results = [
        ["0-0", [], []],
        ["0-0", [("9-0", {"name": "failing", "attempt": "0"})], []],
    ]
    worker._client_override = client

    await asyncio.wait_for(worker.run(stop), timeout=1.0)
    assert failing_calls == 1
    assert healthy_calls == 1
    assert client.acked == ["10-0"]
    assert client.added == []
    assert len(client.xautoclaim_calls) == 2
    assert not worker._retry_tasks
    assert not worker._retry_message_ids


@pytest.mark.asyncio
async def test_worker_retry_backoff_is_capped_and_attempt_increments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom() -> None:
        raise RuntimeError("boom")

    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def record_sleep(delay: float, result: Any = None) -> Any:
        delays.append(delay)
        await real_sleep(0)
        return result

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    registry = {"demo": TaskSpec(name="demo", func=boom, max_attempts=10, backoff_seconds=100.0)}
    worker = TaskWorker(_settings(), redis_manager=None, registry=registry)
    client = FakeClient()
    worker._client_override = client

    await worker._handle(client, "1-0", {"name": "demo", "attempt": "2"}, worker.registry)
    await worker._wait_for_retries()
    assert delays == [60.0]
    assert client.added == [(worker.settings.TASKS_STREAM, {"name": "demo", "attempt": "3"})]
    assert client.acked == ["1-0"]
