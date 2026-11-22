"""Embedding gateway (Zhipu ``embedding-2`` / any OpenAI-compatible endpoint).

The old code called the **sync** ``zhipuai`` SDK inside async routes, blocking
the event loop for the duration of a network round-trip.  Here it is one shared
``httpx.AsyncClient`` + a semaphore + bounded retries + a two-level cache, and
it is the single place that knows how embeddings are produced, so the item tasks
and the RAG tools cannot drift apart.

Failure policy (learned from production):

* a **short, independent timeout** - interactive retrieval must not inherit the
  120 s chat budget;
* **deterministic 4xx are never retried** (a 403 will still be a 403 on the next
  attempt); only 429/5xx/network timeouts get a small bounded retry;
* a process-local **circuit breaker** opens after 3 consecutive failures, or
  immediately on 401/403, and fails in microseconds for the cooldown window.
  Without it, 50 concurrent SSE streams x 3 retries buried the search endpoint.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from typing import Any

import httpx

from src.app.core.cache import TwoLevelCache
from src.app.core.config import Settings
from src.app.core.exceptions import DependencyUnavailableError, FeatureUnavailableError
from src.app.core.http import HttpClientPool
from src.app.core.logging import get_logger, log_extra
from src.app.core.retry import retry_async

logger = get_logger(__name__)

_RETRYABLE = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.RemoteProtocolError,
    httpx.PoolTimeout,
)

#: 4xx that are configuration/permission problems: retrying is pure waste.
_NO_RETRY_STATUS = frozenset({400, 401, 403, 404, 405, 413, 422})
#: 4xx that mean "this provider will not serve embeddings at all right now".
_CIRCUIT_TRIPPING_STATUS = frozenset({401, 403})


class _TransientEmbeddingError(DependencyUnavailableError):
    """Retryable provider failure: 429, 5xx or a malformed transient response."""


class _PermanentEmbeddingError(DependencyUnavailableError):
    """Deterministic 4xx; a retry cannot change the outcome."""


class EmbeddingCircuitBreaker:
    """Minimal in-memory breaker; one per embedding client (process-local).

    ``allow()`` is the fast path: once open, ``embed()`` raises before touching
    the network, so a thundering herd degrades to lexical in microseconds.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = max(1.0, cooldown_seconds)
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0

    @property
    def is_open(self) -> bool:
        return bool(self._open_until) and self._clock() < self._open_until

    @property
    def remaining_cooldown(self) -> float:
        return max(0.0, self._open_until - self._clock()) if self.is_open else 0.0

    def allow(self) -> bool:
        """Return True when a request may be attempted (also handles half-open)."""

        now = self._clock()
        if self._open_until and now < self._open_until:
            return False
        if self._open_until:
            # Cooldown elapsed: allow exactly one probe.  Keep the failure count
            # at the threshold so a single failed probe re-opens immediately.
            self._open_until = 0.0
            self._failures = max(self._failures, self.failure_threshold)
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def record_failure(self, *, deterministic: bool = False) -> None:
        self._failures += 1
        if deterministic or self._failures >= self.failure_threshold:
            self._open_until = self._clock() + self.cooldown_seconds
            self._failures = 0
            logger.warning(
                "embedding circuit opened",
                extra=log_extra(
                    event="embedding_circuit_open",
                    deterministic=deterministic,
                    cooldown_seconds=self.cooldown_seconds,
                ),
            )

    def reset(self) -> None:
        self._failures = 0
        self._open_until = 0.0


class EmbeddingClient:
    def __init__(
        self,
        settings: Settings,
        http_pool: HttpClientPool,
        *,
        cache: TwoLevelCache | None = None,
    ) -> None:
        self.settings = settings
        self.http_pool = http_pool
        self.cache = cache
        self.breaker = EmbeddingCircuitBreaker(
            failure_threshold=settings.EMBEDDING_CIRCUIT_FAILURE_THRESHOLD,
            cooldown_seconds=settings.EMBEDDING_CIRCUIT_COOLDOWN_SECONDS,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.settings.EMBEDDING_ENABLED and self.settings.ZHIPUAI_API_KEY)

    @property
    def circuit_open(self) -> bool:
        return self.breaker.is_open

    def reset_circuit(self) -> None:
        """Test/ops hook: close the breaker and forget the failure history."""

        self.breaker.reset()

    async def embed(self, text: str, *, use_cache: bool = True) -> list[float]:
        cleaned = text.strip()
        if not cleaned:
            raise FeatureUnavailableError("Cannot embed empty text")
        if not self.enabled:
            raise FeatureUnavailableError(
                "Embedding is disabled or ZHIPUAI_API_KEY is missing",
                details={"embedding_enabled": self.settings.EMBEDDING_ENABLED},
            )

        cache_key = self._cache_key(cleaned)
        if use_cache and self.cache is not None:
            cached = await self.cache.get(cache_key)
            if isinstance(cached, list) and cached:
                return [float(value) for value in cached]

        # Fail in microseconds while the breaker is open - no socket, no retry.
        if not self.breaker.allow():
            raise DependencyUnavailableError(
                "Embedding circuit is open; falling back to lexical retrieval",
                details={
                    "cooldown_seconds": round(self.breaker.remaining_cooldown, 3),
                    "reason": "circuit_open",
                },
            )

        vector = await self._request(cleaned)
        if len(vector) != self.settings.EMBEDDING_DIMENSION:
            self.breaker.record_failure()
            raise DependencyUnavailableError(
                "Embedding provider returned an unexpected dimension",
                details={"expected": self.settings.EMBEDDING_DIMENSION, "actual": len(vector)},
            )
        self.breaker.record_success()
        if self.cache is not None:
            await self.cache.set(cache_key, vector)
        return vector

    async def _request(self, text: str) -> list[float]:
        # A dedicated short budget: min(configured embedding timeout, HTTP read
        # timeout).  Never the global chat timeout.
        read_timeout = min(
            self.settings.EMBEDDING_TIMEOUT_SECONDS,
            self.settings.HTTP_READ_TIMEOUT,
        )
        client = self.http_pool.client(
            "embeddings",
            base_url=self.settings.EMBEDDING_BASE_URL,
            headers={"Authorization": f"Bearer {self.settings.ZHIPUAI_API_KEY}"},
            read_timeout=read_timeout,
        )

        async def call() -> list[float]:
            try:
                response = await client.post(
                    "/embeddings",
                    json={"model": self.settings.ZHIPU_EMBEDDING_MODEL, "input": text},
                )
            except _RETRYABLE:
                self.breaker.record_failure()
                raise
            status = response.status_code
            if status in _CIRCUIT_TRIPPING_STATUS:
                # 401/403: the provider rejects this deployment outright.  Open
                # the breaker immediately instead of retrying on every stream.
                self.breaker.record_failure(deterministic=True)
                raise _PermanentEmbeddingError(
                    "Embedding request was rejected",
                    details={"status_code": status, "body": response.text[:300]},
                )
            if status in _NO_RETRY_STATUS:
                self.breaker.record_failure()
                raise _PermanentEmbeddingError(
                    "Embedding request was rejected",
                    details={"status_code": status, "body": response.text[:300]},
                )
            if status == 429 or status >= 500:
                self.breaker.record_failure()
                raise _TransientEmbeddingError(
                    "Embedding provider is throttling or failing",
                    details={"status_code": status},
                )
            if status >= 400:
                self.breaker.record_failure()
                raise _PermanentEmbeddingError(
                    "Embedding request was rejected",
                    details={"status_code": status, "body": response.text[:300]},
                )
            payload: dict[str, Any] = response.json()
            try:
                return [float(value) for value in payload["data"][0]["embedding"]]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                self.breaker.record_failure()
                raise DependencyUnavailableError("Malformed embedding response") from exc

        return await retry_async(
            call,
            attempts=1 + self.settings.EMBEDDING_MAX_RETRIES,
            base_delay=self.settings.LLM_RETRY_BASE_DELAY,
            retry_on=(*_RETRYABLE, _TransientEmbeddingError),
            on_retry=lambda attempt, exc, delay: logger.warning(
                "embedding retry %s after %s: %s", attempt, round(delay, 2), exc
            ),
        )

    def _cache_key(self, text: str) -> str:
        digest = hashlib.sha256(
            f"{self.settings.ZHIPU_EMBEDDING_MODEL}\x00{text}".encode()
        ).hexdigest()
        return f"emb:{digest}"


async def safe_embed(client: Any | None, text: str) -> list[float] | None:
    """Best-effort embedding for retrieval paths.

    Any upstream problem (disabled feature, 4xx, timeout, open circuit) must
    degrade to lexical search instead of failing the tool call.  Returns ``None``
    on every expected failure and logs one concise warning.
    """

    cleaned = (text or "").strip()
    if not cleaned or client is None or not getattr(client, "enabled", False):
        return None
    try:
        vector = await client.embed(cleaned)
    except (
        DependencyUnavailableError,
        FeatureUnavailableError,
        httpx.HTTPError,
        TimeoutError,
    ) as exc:
        logger.warning(
            "semantic retrieval degraded to lexical: %s: %s",
            type(exc).__name__,
            str(exc)[:200],
            extra=log_extra(event="embedding_degraded", error_type=type(exc).__name__),
        )
        return None
    if isinstance(vector, list):
        return [float(value) for value in vector]
    return None


__all__ = ["EmbeddingCircuitBreaker", "EmbeddingClient", "safe_embed"]
