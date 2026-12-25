"""Real Redis 7 checks for TaskWorker backoff and pending-entry recovery.

Run only against an isolated Redis database, for example::

    $env:TASK_WORKER_TEST_REDIS_URL = "redis://127.0.0.1:6379/15"
    pytest tests/integration/test_task_worker_redis.py

Each test uses unique stream/group names and deletes only its own stream keys.
The regular test suite overrides ``REDIS_URL`` to an unreachable port, so this
module deliberately reads its own environment variable instead.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from redis.asyncio import Redis
from src.app.core.config import Settings
from src.app.core.context import get_request_id, get_trace_id
from src.app.core.tasks import TaskSpec, TaskWorker

pytestmark = pytest.mark.skipif(
    not os.getenv("TASK_WORKER_TEST_REDIS_URL"),
    reason=(
        "set TASK_WORKER_TEST_REDIS_URL to an isolated Redis DB "
        "(for example redis://127.0.0.1:6379/15)"
    ),
)


class _RedisManager:
    """Minimal manager surface expected by the real TaskWorker."""

    def __init__(self, client: Redis) -> None:
        self.client = client
        self.active_client = client

    def blocking_client(self, name: str, *, socket_timeout: float | None = None) -> Redis:
        return self.client


def _redis_client() -> Redis:
    return Redis.from_url(os.environ["TASK_WORKER_TEST_REDIS_URL"])


def _worker_settings(
    settings: Settings,
    *,
    stream: str,
    group: str,
    visibility_timeout_ms: int = 60_000,
) -> Settings:
    return settings.model_copy(
        update={
            "TASKS_STREAM": stream,
            "TASKS_GROUP": group,
            "TASKS_VISIBILITY_TIMEOUT_MS": visibility_timeout_ms,
        }
    )


async def _poll_until(
    predicate: Callable[[], Awaitable[bool]], *, limit_seconds: float = 5.0
) -> None:
    deadline = time.monotonic() + limit_seconds
    while time.monotonic() < deadline:
        if await predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("real Redis worker did not reach the expected state before timeout")


async def _pending_count(client: Any, stream: str, group: str) -> int:
    entries = await client.xpending_range(stream, group, "-", "+", 100)
    return len(entries)


@pytest.mark.asyncio
async def test_real_redis_backoff_keeps_consuming_other_tasks(settings: Settings) -> None:
    token = uuid.uuid4().hex
    stream = f"xianxiaobao:test:task-worker:backoff:{token}"
    group = f"test-workers-backoff:{token}"
    client = _redis_client()
    worker_settings = _worker_settings(settings, stream=stream, group=group)
    backoff = 0.4

    events: list[str] = []
    flaky_started: list[float] = []
    first_failure_at: list[float] = []
    healthy_at: list[float] = []
    seen_context: list[tuple[str, str]] = []

    async def flaky() -> None:
        now = time.monotonic()
        flaky_started.append(now)
        seen_context.append((get_trace_id(), get_request_id()))
        if len(flaky_started) == 1:
            first_failure_at.append(now)
            events.append("flaky-fail")
            raise RuntimeError("first attempt fails")
        events.append("flaky-success")

    async def healthy() -> None:
        healthy_at.append(time.monotonic())
        events.append("healthy")

    registry = {
        "flaky": TaskSpec(name="flaky", func=flaky, max_attempts=3, backoff_seconds=backoff),
        "healthy": TaskSpec(name="healthy", func=healthy, max_attempts=3, backoff_seconds=0.0),
    }
    worker = TaskWorker(
        worker_settings,
        _RedisManager(client),
        registry=registry,
        consumer_name=f"backoff-worker-{token}",
    )
    stop = asyncio.Event()
    worker_task: asyncio.Task[None] | None = None
    try:
        # Both entries are already waiting when the Worker starts, so the
        # healthy one can only finish before the retry if backoff is non-blocking.
        await client.xadd(
            stream,
            {
                "name": "flaky",
                "kwargs": "{}",
                "attempt": "0",
                "trace_id": f"trace-{token}",
                "request_id": f"request-{token}",
            },
        )
        await client.xadd(
            stream,
            {"name": "healthy", "kwargs": "{}", "attempt": "0"},
        )
        worker_task = asyncio.create_task(worker.run(stop))

        async def settled() -> bool:
            return (
                bool(healthy_at)
                and len(flaky_started) >= 2
                and await _pending_count(client, stream, group) == 0
            )

        await _poll_until(settled, limit_seconds=6.0)

        assert events == ["flaky-fail", "healthy", "flaky-success"]
        assert healthy_at[0] - first_failure_at[0] < backoff / 2
        assert flaky_started[1] - first_failure_at[0] >= backoff * 0.9
        assert await _pending_count(client, stream, group) == 0
        expected_context = (f"trace-{token}", f"request-{token}")
        assert seen_context == [expected_context, expected_context]

        stop.set()
        await asyncio.wait_for(worker_task, timeout=5.0)
    finally:
        stop.set()
        if worker_task is not None and not worker_task.done():
            worker_task.cancel()
        if worker_task is not None:
            await asyncio.gather(worker_task, return_exceptions=True)
        try:
            # Only this test's stream (which also owns its group and PEL).
            await client.delete(stream, f"{stream}:dead")
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_real_redis_reclaims_pending_entry_after_visibility_timeout(
    settings: Settings,
) -> None:
    token = uuid.uuid4().hex
    stream = f"xianxiaobao:test:task-worker:recovery:{token}"
    group = f"test-workers-recovery:{token}"
    visibility_ms = 1000
    client = _redis_client()
    worker_settings = _worker_settings(
        settings,
        stream=stream,
        group=group,
        visibility_timeout_ms=visibility_ms,
    )

    ran_values: list[int] = []
    ran_at: list[float] = []
    executed = asyncio.Event()

    async def recovered(value: int) -> None:
        ran_values.append(value)
        ran_at.append(time.monotonic())
        executed.set()

    registry = {
        "recovered": TaskSpec(name="recovered", func=recovered, max_attempts=3, backoff_seconds=0.0)
    }
    worker = TaskWorker(
        worker_settings,
        _RedisManager(client),
        registry=registry,
        consumer_name=f"recovery-worker-{token}",
    )
    stop = asyncio.Event()
    worker_task: asyncio.Task[None] | None = None
    try:
        await client.xgroup_create(stream, group, id="0", mkstream=True)
        await client.xadd(
            stream,
            {
                "name": "recovered",
                "kwargs": json.dumps({"value": 41}),
                "attempt": "0",
            },
        )

        # This consumer receives the entry into its PEL and then disconnects
        # without running the task or acknowledging the message.
        crashed_consumer = f"crashed-consumer-{token}"
        crasher = _redis_client()
        try:
            fetched = await crasher.xreadgroup(
                group,
                crashed_consumer,
                {stream: ">"},
                count=1,
                block=1000,
            )
            read_at = time.monotonic()
            assert fetched and fetched[0][1]
        finally:
            await crasher.aclose()

        assert await _pending_count(client, stream, group) == 1

        worker_task = asyncio.create_task(worker.run(stop))

        async def recovered_and_acked() -> bool:
            return executed.is_set() and await _pending_count(client, stream, group) == 0

        await _poll_until(recovered_and_acked, limit_seconds=6.0)
        assert 41 in ran_values
        assert ran_at[0] - read_at >= visibility_ms / 1000 * 0.9
        assert await _pending_count(client, stream, group) == 0

        stop.set()
        await asyncio.wait_for(worker_task, timeout=5.0)
    finally:
        stop.set()
        if worker_task is not None and not worker_task.done():
            worker_task.cancel()
        if worker_task is not None:
            await asyncio.gather(worker_task, return_exceptions=True)
        try:
            await client.delete(stream, f"{stream}:dead")
        finally:
            await client.aclose()
