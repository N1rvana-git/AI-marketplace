"""Async task queue.

Replaces Celery for this codebase.  Celery's worker model is sync-first, which
means an async FastAPI app has to bridge with ``asyncio.run`` per task and cannot
reuse the SQLAlchemy/httpx pools - the PDF calls this out as "严重割裂感".

This implementation is intentionally small:

* tasks are plain ``async def`` functions registered with ``@task(...)``;
* enqueue writes one entry to a Redis Stream (``XADD``);
* a worker process consumes with a consumer group (``XREADGROUP``), acks on
  success and re-enqueues with exponential backoff on failure, then dead-letters
  after ``max_attempts``;
* when Redis is unavailable (or ``TASKS_EAGER=true``, e.g. in tests) tasks run
  in-process, tracked so shutdown can drain them.

The same function can therefore be a request-scoped background task today and a
horizontally scaled worker tomorrow, without rewriting business code.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.app.core.config import Settings
from src.app.core.context import context_snapshot, restored_context
from src.app.core.logging import get_logger, log_extra

logger = get_logger(__name__)

TaskFunc = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    func: TaskFunc
    max_attempts: int = 3
    backoff_seconds: float = 2.0


_registry: dict[str, TaskSpec] = {}


def task(
    name: str | None = None,
    *,
    max_attempts: int = 3,
    backoff_seconds: float = 2.0,
) -> Callable[[TaskFunc], TaskFunc]:
    """Register an async function as a dispatchable task."""

    def decorator(func: TaskFunc) -> TaskFunc:
        task_name = name or f"{func.__module__}.{func.__name__}"
        if task_name in _registry:
            raise RuntimeError(f"duplicate task name: {task_name}")
        _registry[task_name] = TaskSpec(
            name=task_name,
            func=func,
            max_attempts=max_attempts,
            backoff_seconds=backoff_seconds,
        )
        return func

    return decorator


def get_registry() -> Mapping[str, TaskSpec]:
    return dict(_registry)


def clear_registry() -> None:
    """Test helper."""

    _registry.clear()


class TaskDispatcher(Protocol):
    async def enqueue(self, name: str, **kwargs: Any) -> str | None: ...

    async def drain(self, grace_seconds: float = 10.0) -> None: ...

    async def aclose(self) -> None: ...


class InProcessDispatcher:
    """Runs tasks as local asyncio tasks (tests, dev, Redis-down fallback)."""

    def __init__(
        self, settings: Settings, *, registry: Mapping[str, TaskSpec] | None = None
    ) -> None:
        self.settings = settings
        self.registry = dict(registry or _registry)
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    async def enqueue(self, name: str, **kwargs: Any) -> str | None:
        spec = self.registry.get(name)
        if spec is None:
            logger.error("unknown task", extra=log_extra(event="task_unknown", task=name))
            return None
        if self._closed:
            logger.warning("dispatcher closed, dropping task", extra=log_extra(task=name))
            return None
        job_id = uuid.uuid4().hex
        snapshot = context_snapshot()

        async def runner() -> None:
            with restored_context(snapshot):
                try:
                    await spec.func(**kwargs)
                    logger.info(
                        "task completed",
                        extra=log_extra(event="task_completed", task=name, job_id=job_id),
                    )
                except Exception:
                    logger.exception(
                        "task failed",
                        extra=log_extra(event="task_failed", task=name, job_id=job_id),
                    )

        local_task = asyncio.create_task(runner(), name=f"task:{name}:{job_id}")
        self._tasks.add(local_task)
        local_task.add_done_callback(self._tasks.discard)
        return job_id

    async def drain(self, grace_seconds: float = 10.0) -> None:
        if not self._tasks:
            return
        pending = list(self._tasks)
        done, still_pending = await asyncio.wait(pending, timeout=grace_seconds)
        for item in still_pending:
            item.cancel()
        for item in done:
            with contextlib.suppress(Exception):
                item.result()

    async def aclose(self) -> None:
        self._closed = True
        await self.drain(grace_seconds=5.0)


class RedisStreamDispatcher:
    def __init__(
        self,
        settings: Settings,
        redis_manager: Any,
        *,
        fallback: InProcessDispatcher | None = None,
    ) -> None:
        self.settings = settings
        self.redis_manager = redis_manager
        self.fallback = fallback

    @property
    def _client(self) -> Any | None:
        return getattr(self.redis_manager, "client", None)

    async def enqueue(self, name: str, **kwargs: Any) -> str | None:
        client = self._client
        if client is None:
            if self.fallback is not None:
                return await self.fallback.enqueue(name, **kwargs)
            logger.error("no redis and no fallback dispatcher", extra=log_extra(task=name))
            return None
        payload = {
            "name": name,
            "kwargs": json.dumps(kwargs, ensure_ascii=False, default=str),
            "attempt": "0",
            "trace_id": context_snapshot().get("trace_id", ""),
            "request_id": context_snapshot().get("request_id", ""),
            "enqueued_at": str(time.time()),
        }
        try:
            message_id = await client.xadd(self.settings.TASKS_STREAM, payload, maxlen=100_000)
            logger.info("task enqueued", extra=log_extra(event="task_enqueued", task=name))
            return str(message_id)
        except Exception:
            logger.exception(
                "task enqueue failed", extra=log_extra(event="task_enqueue_failed", task=name)
            )
            if self.fallback is not None:
                return await self.fallback.enqueue(name, **kwargs)
            return None

    async def drain(self, grace_seconds: float = 10.0) -> None:
        if self.fallback is not None:
            await self.fallback.drain(grace_seconds)

    async def aclose(self) -> None:
        if self.fallback is not None:
            await self.fallback.aclose()


def build_dispatcher(
    settings: Settings,
    redis_manager: Any | None,
    *,
    registry: Mapping[str, TaskSpec] | None = None,
) -> TaskDispatcher:
    eager = InProcessDispatcher(settings, registry=registry)
    if settings.tasks_eager or not settings.TASKS_ENABLED:
        return eager
    client = getattr(redis_manager, "active_client", None) if redis_manager is not None else None
    if client is None:
        return eager
    return RedisStreamDispatcher(settings, redis_manager, fallback=eager)


def _message_key(message_id: Any) -> str:
    return message_id.decode() if isinstance(message_id, bytes) else str(message_id)


@dataclass
class TaskWorker:
    """Redis Streams consumer with at-least-once delivery.

    A retryable failure leaves the original stream entry pending and schedules
    one tracked background delivery after its backoff; the original is ACKed
    only after the next attempt was XADDed.  A crash or cancellation before the
    ACK therefore leaves the entry recoverable through the consumer PEL.

    Delivery is at-least-once, not exactly-once: ACK/XADD failures and
    XAUTOCLAIM after a long-running or stopped worker can duplicate execution,
    so task functions must remain idempotent.  TASKS_VISIBILITY_TIMEOUT_MS
    should exceed the longest normal execution and retry-backoff window of the
    configured tasks; the default 60 seconds is not a universal bound.
    """

    settings: Settings
    redis_manager: Any
    registry: Mapping[str, TaskSpec] | None = None
    consumer_name: str = field(default_factory=lambda: f"{socket.gethostname()}-{os.getpid()}")
    _running: bool = False
    _client_override: Any | None = None
    _retry_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    _retry_message_ids: set[str] = field(default_factory=set)
    _retry_keys: dict[asyncio.Task[None], str] = field(default_factory=dict)

    @property
    def _client(self) -> Any | None:
        if self._client_override is not None:
            return self._client_override
        factory = getattr(self.redis_manager, "blocking_client", None)
        if callable(factory):
            self._client_override = factory("worker", socket_timeout=None)
        if self._client_override is None:
            self._client_override = getattr(self.redis_manager, "client", None)
        return self._client_override

    async def _ensure_group(self) -> None:
        client = self._client
        if client is None:
            raise RuntimeError("redis is required to run the task worker")
        try:
            await client.xgroup_create(
                self.settings.TASKS_STREAM,
                self.settings.TASKS_GROUP,
                id="0",
                mkstream=True,
            )
        except Exception as exc:  # BUSYGROUP == already exists
            if "BUSYGROUP" not in str(exc):
                raise

    async def run(self, stop_event: asyncio.Event) -> None:
        client = self._client
        if client is None:
            raise RuntimeError("redis is required to run the task worker")
        await self._ensure_group()
        registry = dict(self.registry or _registry)
        self._running = True
        logger.info(
            "task worker started",
            extra=log_extra(
                event="worker_started",
                stream=self.settings.TASKS_STREAM,
                consumer=self.consumer_name,
            ),
        )
        try:
            while not stop_event.is_set():
                # Recover idle PEL entries even when no normal traffic arrives.
                await self._reclaim_pending(client, registry)
                if stop_event.is_set():
                    break
                try:
                    batches = await client.xreadgroup(
                        self.settings.TASKS_GROUP,
                        self.consumer_name,
                        {self.settings.TASKS_STREAM: ">"},
                        count=10,
                        block=1000,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # One concise line: a transient Redis hiccup must not print a
                    # traceback every second.
                    logger.warning("task worker read failed: %s: %s", type(exc).__name__, exc)
                    await asyncio.sleep(1.0)
                    continue
                if not batches:
                    continue
                for _stream, messages in batches:
                    for message_id, fields in messages:
                        await self._handle_safely(client, message_id, fields, registry)
        finally:
            self._running = False
            await self._cancel_retries()
            logger.info("task worker stopped", extra=log_extra(event="worker_stopped"))

    async def _reclaim_pending(self, client: Any, registry: Mapping[str, TaskSpec]) -> None:
        """Claim idle pending entries page by page and execute them normally."""

        cursor = "0-0"
        while True:
            try:
                result = await client.xautoclaim(
                    self.settings.TASKS_STREAM,
                    self.settings.TASKS_GROUP,
                    self.consumer_name,
                    self.settings.TASKS_VISIBILITY_TIMEOUT_MS,
                    start_id=cursor,
                    count=10,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Like a failed XREADGROUP, a transient reclaim error must not
                # tear down the consumer; the next loop starts a fresh scan.
                logger.warning("task worker xautoclaim failed: %s: %s", type(exc).__name__, exc)
                return
            if not result:
                return
            next_cursor = _message_key(result[0])
            messages = result[1] if len(result) > 1 else []
            for message_id, fields in messages or []:
                if not fields:
                    # The stream entry was deleted while its PEL reference
                    # remained; there is no payload that can be executed.
                    continue
                if _message_key(message_id) in self._retry_message_ids:
                    # This Worker still owns the delayed delivery and has not
                    # ACKed the original.  Reclaiming it here would run it early.
                    continue
                await self._handle_safely(client, message_id, fields, registry)
            if next_cursor in {"0-0", "0"} or next_cursor == cursor:
                return
            cursor = next_cursor

    async def _handle_safely(
        self,
        client: Any,
        message_id: Any,
        fields: Mapping[str, Any],
        registry: Mapping[str, TaskSpec],
    ) -> None:
        try:
            await self._handle(client, message_id, fields, registry)
        except asyncio.CancelledError:
            raise
        except Exception:
            # A failed ACK/XADD/dead-letter write leaves the original pending.
            # Log it and keep consuming other entries instead of killing run().
            logger.exception("task worker failed to process message %s", message_id)

    def _retire_retry_task(self, task: asyncio.Task[None]) -> None:
        self._retry_tasks.discard(task)
        message_key = self._retry_keys.pop(task, None)
        if message_key is not None and message_key not in self._retry_keys.values():
            self._retry_message_ids.discard(message_key)

    def _on_retry_done(self, task: asyncio.Task[None]) -> None:
        self._retire_retry_task(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            # The delayed coroutine handles expected Redis errors itself; this
            # is the final reaping point for anything unexpected (including a
            # task cancelled before its first step).
            with contextlib.suppress(Exception):
                logger.error("scheduled task retry crashed: %s", exc)

    def _schedule_retry(
        self,
        client: Any,
        message_id: Any,
        fields: dict[str, Any],
        next_attempt: int,
        delay: float,
        snapshot: dict[str, str],
        task_name: str,
    ) -> None:
        message_key = _message_key(message_id)
        self._retry_message_ids.add(message_key)
        task: asyncio.Task[None] = asyncio.create_task(
            self._retry_later(
                client,
                message_id,
                fields,
                next_attempt,
                delay,
                snapshot,
                task_name,
            ),
            name=f"task-retry:{task_name}:{message_key}",
        )
        self._retry_tasks.add(task)
        self._retry_keys[task] = message_key
        task.add_done_callback(self._on_retry_done)

    async def _retry_later(
        self,
        client: Any,
        message_id: Any,
        fields: dict[str, Any],
        next_attempt: int,
        delay: float,
        snapshot: dict[str, str],
        task_name: str,
    ) -> None:
        with restored_context(snapshot):
            try:
                await asyncio.sleep(delay)
                # Keep the original pending until the replacement attempt is
                # safely in the stream.  A crash in between can duplicate work,
                # but can never lose the retry.
                await client.xadd(
                    self.settings.TASKS_STREAM,
                    {**fields, "attempt": str(next_attempt)},
                    maxlen=100_000,
                )
                await client.xack(self.settings.TASKS_STREAM, self.settings.TASKS_GROUP, message_id)
                logger.info(
                    "task retry enqueued",
                    extra=log_extra(
                        event="task_retry_enqueued", task=task_name, attempt=next_attempt
                    ),
                )
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    logger.info(
                        "scheduled task retry cancelled",
                        extra=log_extra(
                            event="task_retry_cancelled", task=task_name, attempt=next_attempt
                        ),
                    )
                raise
            except Exception:
                # No ACK here: the original remains in the PEL for recovery.
                with contextlib.suppress(Exception):
                    logger.exception(
                        "scheduled task retry failed; original message remains pending",
                        extra=log_extra(
                            event="task_retry_failed", task=task_name, attempt=next_attempt
                        ),
                    )

    async def _wait_for_retries(self) -> None:
        """Wait for currently scheduled deliveries and retire their tracking."""

        while self._retry_tasks:
            tasks = list(self._retry_tasks)
            await asyncio.gather(*tasks, return_exceptions=True)
            for task in tasks:
                self._retire_retry_task(task)

    async def _cancel_retries(self) -> None:
        tasks = list(self._retry_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for task in tasks:
            self._retire_retry_task(task)

    async def _handle(
        self,
        client: Any,
        message_id: Any,
        fields: Mapping[str, Any],
        registry: Mapping[str, TaskSpec],
    ) -> None:
        decoded: dict[str, Any] = {
            (key.decode() if isinstance(key, bytes) else str(key)): (
                value.decode() if isinstance(value, bytes) else value
            )
            for key, value in fields.items()
        }
        name = decoded.get("name", "")
        attempt = int(decoded.get("attempt", "0") or 0)
        snapshot: dict[str, str] = {
            "trace_id": decoded.get("trace_id", ""),
            "request_id": decoded.get("request_id", ""),
            "user_id": "",
            "route": "",
        }
        spec = registry.get(name)
        if spec is None:
            logger.error("unknown task in stream", extra=log_extra(event="task_unknown", task=name))
            await client.xack(self.settings.TASKS_STREAM, self.settings.TASKS_GROUP, message_id)
            return

        try:
            kwargs = json.loads(decoded.get("kwargs", "{}"))
            with restored_context(snapshot):
                await spec.func(**kwargs)
            await client.xack(self.settings.TASKS_STREAM, self.settings.TASKS_GROUP, message_id)
            logger.info(
                "task completed",
                extra=log_extra(event="task_completed", task=name, attempt=attempt),
            )
        except Exception as exc:
            next_attempt = attempt + 1
            if next_attempt >= spec.max_attempts:
                logger.exception(
                    "task dead-lettered",
                    extra=log_extra(event="task_dead_letter", task=name, attempt=attempt),
                )
                await client.xadd(
                    f"{self.settings.TASKS_STREAM}:dead",
                    {**decoded, "error": str(exc)[:500]},
                    maxlen=10_000,
                )
                await client.xack(self.settings.TASKS_STREAM, self.settings.TASKS_GROUP, message_id)
            else:
                delay = min(60.0, spec.backoff_seconds * (2**attempt))
                logger.warning(
                    "task failed, retrying",
                    extra=log_extra(
                        event="task_retry", task=name, attempt=next_attempt, delay=delay
                    ),
                )
                self._schedule_retry(
                    client,
                    message_id,
                    decoded,
                    next_attempt,
                    delay,
                    snapshot,
                    name,
                )


__all__ = [
    "InProcessDispatcher",
    "RedisStreamDispatcher",
    "TaskDispatcher",
    "TaskSpec",
    "TaskWorker",
    "build_dispatcher",
    "clear_registry",
    "get_registry",
    "task",
]
