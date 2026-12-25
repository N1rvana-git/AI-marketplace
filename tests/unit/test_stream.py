"""SSE stream buffer, thread lock and frame encoding."""

from __future__ import annotations

import asyncio

import pytest
from src.app.modules.chat.stream import (
    InMemoryStreamBuffer,
    ThreadLockManager,
    sse_frame,
)


@pytest.mark.asyncio
async def test_append_and_replay_after_cursor() -> None:
    buffer = InMemoryStreamBuffer()
    first = await buffer.append("t1", "token", {"text": "a"})
    second = await buffer.append("t1", "token", {"text": "b"})

    entries = await buffer.read("t1", None, block_ms=10)
    assert [entry.id for entry in entries] == [first, second]

    tail = await buffer.read("t1", first, block_ms=10)
    assert [entry.id for entry in tail] == [second]
    assert tail[0].data == {"text": "b"}


@pytest.mark.asyncio
async def test_read_blocks_then_returns_new_entries() -> None:
    buffer = InMemoryStreamBuffer()

    async def produce() -> None:
        await asyncio.sleep(0.05)
        await buffer.append("t2", "done", {})

    task = asyncio.create_task(produce())
    entries = await buffer.read("t2", None, block_ms=1000)
    await task
    assert len(entries) == 1
    assert entries[0].event == "done"


@pytest.mark.asyncio
async def test_read_times_out_quietly() -> None:
    buffer = InMemoryStreamBuffer()
    entries = await buffer.read("missing", None, block_ms=20)
    assert entries == []


@pytest.mark.asyncio
async def test_buffer_is_bounded() -> None:
    buffer = InMemoryStreamBuffer(maxlen=3)
    for index in range(5):
        await buffer.append("t3", "token", {"i": index})
    entries = await buffer.read("t3", None, block_ms=10)
    assert [entry.data["i"] for entry in entries] == [2, 3, 4]


@pytest.mark.asyncio
async def test_buffer_is_scoped_per_run_key() -> None:
    """A new turn on the same thread must not see the previous turn's frames."""

    buffer = InMemoryStreamBuffer()
    await buffer.append("chat:1:turn-a", "token", {"text": "旧"})
    await buffer.append("chat:1:turn-a", "done", {})
    await buffer.append("chat:1:turn-b", "token", {"text": "新"})

    old = await buffer.read("chat:1:turn-a", None, block_ms=10)
    new = await buffer.read("chat:1:turn-b", None, block_ms=10)
    assert [entry.event for entry in old] == ["token", "done"]
    assert [entry.data["text"] for entry in new] == ["新"]


@pytest.mark.asyncio
async def test_thread_lock_is_exclusive_and_reentrant_after_release() -> None:
    manager = ThreadLockManager(redis_manager=None, ttl=30)

    async with manager.hold("thread", "run-a") as first:
        assert first
        async with manager.hold("thread", "run-b") as second:
            assert second is False

    async with manager.hold("thread", "run-c") as third:
        assert third


class FakeRedisLockClient:
    """In-memory Redis lock surface with injectable availability, no timing."""

    def __init__(self) -> None:
        self.active_client: FakeRedisLockClient | None = self
        self.keys: dict[str, str] = {}
        self.set_calls: list[tuple[str, str, bool, int | None]] = []
        self.eval_calls: list[tuple[str, str, str, tuple[object, ...]]] = []
        self.fail_set = False
        self.fail_eval = False

    async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None) -> bool:
        self.set_calls.append((key, value, nx, ex))
        if self.fail_set:
            raise ConnectionError("redis set unavailable")
        if nx and key in self.keys:
            return False
        self.keys[key] = value
        return True

    async def eval(self, script: str, _numkeys: int, key: str, owner: str, *args: object) -> int:
        self.eval_calls.append((script, key, owner, args))
        if self.fail_eval:
            raise ConnectionError("redis eval unavailable")
        if self.keys.get(key) != owner:
            return 0
        if not args:
            self.keys.pop(key, None)
        return 1


@pytest.mark.asyncio
async def test_thread_lock_fallback_is_exclusive_for_different_runs() -> None:
    client = FakeRedisLockClient()
    client.fail_set = True
    manager = ThreadLockManager(redis_manager=client, ttl=30)

    async with manager.hold("thread", "run-a") as first:
        assert first is True
        assert manager._local == {"thread": "run-a"}
        # Redis is still failing, so run-b takes the fallback path and must not
        # overwrite run-a's owner record.
        assert await manager._acquire("thread", "run-b") is False
        assert manager._local == {"thread": "run-a"}

    assert manager._local == {}
    assert client.eval_calls == []


@pytest.mark.asyncio
async def test_local_lock_release_follows_acquired_mode_after_redis_recovers() -> None:
    client = FakeRedisLockClient()
    client.fail_set = True
    manager = ThreadLockManager(redis_manager=client, ttl=30)

    async with manager.hold("thread", "run-a") as first:
        assert first is True
        assert manager._local == {"thread": "run-a"}
        # The active client is callable again before release; the existing
        # process-local lease must still be released locally.
        client.fail_set = False
        # Redis recovery must not let a second run overlap the local owner.
        assert await manager._acquire("thread", "run-b") is False
        assert manager._local == {"thread": "run-a"}
        assert client.keys == {}

    assert manager._local == {}
    assert client.eval_calls == []

    # A later degraded acquisition must not be blocked by a stale local owner.
    client.active_client = None
    async with manager.hold("thread", "run-b") as second:
        assert second is True
        assert manager._local == {"thread": "run-b"}
    assert manager._local == {}


@pytest.mark.asyncio
async def test_redis_lock_release_does_not_pollute_local_fallback() -> None:
    client = FakeRedisLockClient()
    manager = ThreadLockManager(redis_manager=client, ttl=30)

    async with manager.hold("thread", "run-a") as first:
        assert first is True
        assert client.keys == {"chat:lock:thread": "run-a"}
        assert manager._local == {}
        client.active_client = None
        client.fail_eval = True
        # Even while Redis is gone, a fallback request cannot overlap the
        # Redis-backed owner held by this same process.
        assert await manager._acquire("thread", "run-b") is False
        assert manager._local == {}

    assert manager._local == {}
    assert client.keys["chat:lock:thread"] == "run-a"
    assert len(client.eval_calls) == 1
    assert client.eval_calls[0][1:3] == ("chat:lock:thread", "run-a")

    async with manager.hold("thread", "run-b") as second:
        assert second is True
        assert manager._local == {"thread": "run-b"}
    assert manager._local == {}


@pytest.mark.asyncio
async def test_redis_lock_keeps_nx_ttl_and_owner_checked_release() -> None:
    client = FakeRedisLockClient()
    owner = ThreadLockManager(redis_manager=client, ttl=17)
    contender = ThreadLockManager(redis_manager=client, ttl=17)

    async with owner.hold("thread", "run-a") as acquired:
        assert acquired is True
        assert client.set_calls == [("chat:lock:thread", "run-a", True, 17)]
        assert await contender._acquire("thread", "run-b") is False
        assert contender._local == {}
        assert client.set_calls[-1] == ("chat:lock:thread", "run-b", True, 17)

    assert client.keys == {}
    assert len(client.eval_calls) == 1
    unlock_script, key, unlock_owner, args = client.eval_calls[0]
    assert "redis.call" in unlock_script
    assert (key, unlock_owner, args) == ("chat:lock:thread", "run-a", ())
    assert owner._local == {}
    assert contender._local == {}


def test_sse_frame_includes_id_and_event() -> None:
    frame = sse_frame("token", {"text": "你"}, event_id="12-0")
    assert frame.startswith("id: 12-0\nevent: token\ndata: ")
    assert frame.endswith("\n\n")
    assert "你" in frame


def test_stream_buffer_prefers_blocking_redis_client() -> None:
    """A BLOCK read must not share the 1s-socket-timeout client."""

    from src.app.modules.chat.stream import RedisStreamBuffer, build_stream_buffer

    blocking = object()
    calls: list[tuple[str, float | None]] = []

    class FakeManager:
        active_client = object()

        def blocking_client(self, name: str, *, socket_timeout=None):
            calls.append((name, socket_timeout))
            return blocking

    buffer = build_stream_buffer(FakeManager(), ttl=60, maxlen=10)
    assert isinstance(buffer, RedisStreamBuffer)
    assert buffer.client is blocking
    assert calls == [("sse", None)]


def test_stream_buffer_falls_back_when_redis_is_down() -> None:
    from src.app.modules.chat.stream import InMemoryStreamBuffer, build_stream_buffer

    class DownManager:
        active_client = None

        def blocking_client(self, name: str, *, socket_timeout=None):
            # Real RedisManager returns None when the PING never succeeded.
            return None

    assert isinstance(build_stream_buffer(DownManager(), ttl=60, maxlen=10), InMemoryStreamBuffer)
    assert isinstance(build_stream_buffer(None, ttl=60, maxlen=10), InMemoryStreamBuffer)
