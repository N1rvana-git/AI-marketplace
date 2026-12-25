"""Vision service: lazy loading, validation and graceful degradation."""

from __future__ import annotations

import asyncio
import gc
import sys
import threading
from contextlib import suppress
from typing import Any

import pytest
from src.app.core.config import Settings
from src.app.core.exceptions import FeatureUnavailableError, ValidationError
from src.app.modules.items.vision import VisionService


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "ENVIRONMENT": "test",
        "SECRET_KEY": "x" * 48,
        "DATABASE_URL": "sqlite+aiosqlite:///:memory:",
        "VISION_ENABLED": True,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.mark.asyncio
async def test_disabled_vision_raises_feature_unavailable() -> None:
    service = VisionService(_settings(VISION_ENABLED=False))
    assert service.available is False

    with pytest.raises(FeatureUnavailableError, match="disabled"):
        await service.image_embedding(b"image")


@pytest.mark.asyncio
async def test_invalid_image_payloads_are_rejected() -> None:
    service = VisionService(_settings())
    with pytest.raises(ValidationError, match="empty"):
        await service.image_embedding(b"")
    with pytest.raises(ValidationError, match="too large"):
        await service.image_embedding(b"x" * (10 * 1024 * 1024 + 1))


@pytest.mark.asyncio
async def test_empty_text_is_rejected() -> None:
    service = VisionService(_settings())
    with pytest.raises(ValidationError, match="empty"):
        await service.text_embedding("   ")


@pytest.mark.asyncio
async def test_missing_model_raises_after_load_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    service = VisionService(_settings())

    class FailingModel:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> Any:
            raise RuntimeError("boom")

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    fake_transformers = types.SimpleNamespace(
        ChineseCLIPModel=FailingModel,
        ChineseCLIPProcessor=types.SimpleNamespace(from_pretrained=lambda *_a, **_k: object()),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    with pytest.raises(FeatureUnavailableError, match="not available"):
        service._ensure_loaded()
    assert service._load_error == "boom"
    assert service.available is False
    with pytest.raises(FeatureUnavailableError, match="unavailable"):
        service._ensure_loaded()


@pytest.mark.asyncio
async def test_embeddings_delegate_to_the_thread_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    service = VisionService(_settings())
    monkeypatch.setattr(service, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(service, "_image_embedding_sync", lambda _b: [0.1, 0.2])
    monkeypatch.setattr(service, "_text_embedding_sync", lambda _t: [0.3])
    monkeypatch.setattr(service, "_predict_tags_sync", lambda _b, _c: ["相机"])

    assert await service.image_embedding(b"image") == [0.1, 0.2]
    assert await service.text_embedding("相机") == [0.3]
    assert await service.predict_tags(b"image", ["相机", "手机"]) == ["相机"]


def test_require_model_and_normalise(monkeypatch: pytest.MonkeyPatch) -> None:
    service = VisionService(_settings())
    with pytest.raises(FeatureUnavailableError, match="not loaded"):
        service._require_model()

    class FakeTensor:
        def norm(self, *args: object, **kwargs: object) -> FakeTensor:
            return self

        def __truediv__(self, other: object) -> list[float]:
            return [1.0]

    class WithPooler:
        pooler_output = FakeTensor()

    class WithHidden:
        class _Hidden:
            def __getitem__(self, item: object) -> FakeTensor:
                return FakeTensor()

        last_hidden_state = _Hidden()

    assert VisionService._normalise(WithPooler()) == [1.0]
    assert VisionService._normalise(WithHidden()) == [1.0]
    assert VisionService._normalise(FakeTensor()) == [1.0]


def test_available_is_false_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    service = VisionService(_settings())
    monkeypatch.setitem(sys.modules, "torch", None)
    assert service.available is False


@pytest.mark.asyncio
async def test_cold_load_is_single_flight_and_survives_caller_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    started = threading.Event()
    loaded = threading.Event()
    condition = threading.Condition()
    loader_calls = 0
    loader_threads: set[int] = set()
    active_loaders = 0

    def blocking_ensure_loaded() -> None:
        nonlocal loader_calls, active_loaders
        if loaded.is_set():
            return
        with condition:
            loader_calls += 1
            loader_threads.add(threading.get_ident())
            active_loaders += 1
            condition.notify_all()
        started.set()
        try:
            if not release.wait(timeout=5.0):
                raise RuntimeError("test loader was not released")
            loaded.set()
        finally:
            with condition:
                active_loaders -= 1
                condition.notify_all()

    service = VisionService(_settings(VISION_TIMEOUT_SECONDS=0.05))
    monkeypatch.setattr(service, "_ensure_loaded", blocking_ensure_loaded)

    def fake_image(_: bytes) -> list[float]:
        service._ensure_loaded()
        return [0.1, 0.2]

    def fake_text(_: str) -> list[float]:
        service._ensure_loaded()
        return [0.3]

    def fake_tags(_: bytes, __: list[str]) -> list[str]:
        service._ensure_loaded()
        return ["相机"]

    monkeypatch.setattr(service, "_image_embedding_sync", fake_image)
    monkeypatch.setattr(service, "_text_embedding_sync", fake_text)
    monkeypatch.setattr(service, "_predict_tags_sync", fake_tags)

    first = asyncio.create_task(service.image_embedding(b"image"))
    outcomes: list[BaseException | None] = []
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2.0), timeout=2.0)
        calls = (
            lambda: first,
            lambda: service.text_embedding("相机"),
            lambda: service.predict_tags(b"image", ["相机", "手机"]),
        )
        for call in calls:
            try:
                await asyncio.wait_for(call(), timeout=2.0)
            except Exception as exc:
                outcomes.append(exc)
            else:
                outcomes.append(None)

        assert len(outcomes) == 3
        assert all(isinstance(exc, FeatureUnavailableError) for exc in outcomes), outcomes
        assert all(
            exc.status_code == 503 for exc in outcomes if isinstance(exc, FeatureUnavailableError)
        )
        with condition:
            assert loader_calls == 1
            assert len(loader_threads) == 1
            assert active_loaders == 1
    finally:
        release.set()
        with condition:
            condition.wait_for(lambda: active_loaders == 0, timeout=5.0)
        with suppress(Exception):
            await asyncio.wait_for(first, timeout=5.0)
        load_task = getattr(service, "_load_task", None)
        if load_task is not None:
            with suppress(Exception):
                await asyncio.wait_for(asyncio.shield(load_task), timeout=5.0)

    with condition:
        assert loader_calls == 1
        assert len(loader_threads) == 1
        assert active_loaders == 0

    assert await service.image_embedding(b"image") == [0.1, 0.2]
    assert await service.text_embedding("相机") == [0.3]
    assert await service.predict_tags(b"image", ["相机", "手机"]) == ["相机"]
    assert loader_calls == 1


@pytest.mark.asyncio
async def test_async_load_failure_is_cached_and_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = VisionService(_settings(VISION_TIMEOUT_SECONDS=1.0))
    attempts = 0

    def fail_immediately() -> None:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("download failed")

    def unexpected_inference(*args: object, **kwargs: object) -> None:
        service._ensure_loaded()
        raise AssertionError("inference must not start without a loaded model")

    monkeypatch.setattr(service, "_ensure_loaded", fail_immediately)
    monkeypatch.setattr(service, "_image_embedding_sync", unexpected_inference)
    monkeypatch.setattr(service, "_text_embedding_sync", unexpected_inference)
    monkeypatch.setattr(service, "_predict_tags_sync", unexpected_inference)

    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    try:
        calls = (
            lambda: service.image_embedding(b"image"),
            lambda: service.text_embedding("相机"),
            lambda: service.predict_tags(b"image", ["相机", "手机"]),
            lambda: service.image_embedding(b"image"),
        )
        for call in calls:
            with pytest.raises(FeatureUnavailableError) as excinfo:
                await asyncio.wait_for(call(), timeout=1.0)
            assert excinfo.value.status_code == 503
            assert attempts == 1
        await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert attempts == 1
    assert "download failed" in (service._load_error or "")
    assert unhandled == []


@pytest.mark.asyncio
async def test_failed_load_after_caller_timeout_is_reaped_and_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    started = threading.Event()
    finished = threading.Event()
    service = VisionService(_settings(VISION_TIMEOUT_SECONDS=0.05))
    attempts = 0

    def fail_later() -> None:
        nonlocal attempts
        attempts += 1
        started.set()
        try:
            if not release.wait(timeout=5.0):
                raise RuntimeError("test loader was not released")
            raise RuntimeError("late download failure")
        finally:
            finished.set()

    def unexpected_inference(*args: object, **kwargs: object) -> None:
        service._ensure_loaded()
        raise AssertionError("inference must not start without a loaded model")

    monkeypatch.setattr(service, "_ensure_loaded", fail_later)
    monkeypatch.setattr(service, "_image_embedding_sync", unexpected_inference)
    monkeypatch.setattr(service, "_text_embedding_sync", unexpected_inference)
    monkeypatch.setattr(service, "_predict_tags_sync", unexpected_inference)

    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    try:
        call = asyncio.create_task(service.image_embedding(b"image"))
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2.0), timeout=2.0)
        with pytest.raises(FeatureUnavailableError):
            await asyncio.wait_for(call, timeout=2.0)
        load_task = getattr(service, "_load_task", None)
        if load_task is not None:
            assert not load_task.done()

        release.set()
        assert await asyncio.wait_for(asyncio.to_thread(finished.wait, 5.0), timeout=5.0)
        for _ in range(200):
            if service._load_error is not None:
                break
            await asyncio.sleep(0.01)
        gc.collect()
        await asyncio.sleep(0)

        assert "late download failure" in (service._load_error or "")
        with pytest.raises(FeatureUnavailableError):
            await service.text_embedding("相机")
        assert attempts == 1
    finally:
        release.set()
        with suppress(Exception, asyncio.CancelledError):
            await asyncio.wait_for(asyncio.to_thread(finished.wait, 5.0), timeout=5.0)
        load_task = getattr(service, "_load_task", None)
        if load_task is not None:
            with suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(load_task), timeout=5.0)
        loop.set_exception_handler(previous_handler)

    assert attempts == 1
    assert unhandled == []


@pytest.mark.asyncio
async def test_inference_timeouts_are_controlled_and_do_not_mark_model_unloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeout_seconds = 0.05
    release = threading.Event()
    started_events = [threading.Event() for _ in range(3)]
    finished_events = [threading.Event() for _ in range(3)]
    worker_thread_ids: list[int] = []
    load_calls = 0

    service = VisionService(_settings(VISION_TIMEOUT_SECONDS=timeout_seconds))

    def publish_fake_model() -> None:
        nonlocal load_calls
        load_calls += 1
        service._processor = object()
        service._model = object()

    monkeypatch.setattr(service, "_ensure_loaded", publish_fake_model)
    monkeypatch.setattr(service, "_image_embedding_sync", lambda _image: [0.0])

    # Run one real public access so the Phase-2 shared load task publishes the
    # model once, then keep that load task identity for the post-timeout check.
    assert await service.image_embedding(b"image") == [0.0]
    assert load_calls == 1
    load_task = service._load_task
    assert load_task is not None
    assert load_task.done()
    assert load_task.exception() is None
    assert service._load_error is None

    def blocking_inference(index: int, result: Any) -> Any:
        def run(*args: Any, **kwargs: Any) -> Any:
            worker_thread_ids.append(threading.get_ident())
            started_events[index].set()
            try:
                if not release.wait(timeout=5.0):
                    raise RuntimeError("test inference worker was not released")
            finally:
                finished_events[index].set()
            return result

        return run

    monkeypatch.setattr(
        service,
        "_image_embedding_sync",
        blocking_inference(0, [0.1, 0.2]),
    )
    monkeypatch.setattr(
        service,
        "_text_embedding_sync",
        blocking_inference(1, [0.3]),
    )
    monkeypatch.setattr(
        service,
        "_predict_tags_sync",
        blocking_inference(2, ["相机"]),
    )

    tasks = [
        asyncio.create_task(service.image_embedding(b"image")),
        asyncio.create_task(service.text_embedding("相机")),
        asyncio.create_task(service.predict_tags(b"image", ["相机", "手机"])),
    ]
    results: list[Any] = []
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for started in started_events:
            assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2.0), timeout=3.0)
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for finished in finished_events:
            await asyncio.wait_for(asyncio.to_thread(finished.wait, 5.0), timeout=6.0)

    assert all(event.is_set() for event in started_events)
    assert all(event.is_set() for event in finished_events)
    assert len(worker_thread_ids) == 3
    assert len(set(worker_thread_ids)) == 3

    stages = ("image_embedding", "text_embedding", "predict_tags")
    for result, stage in zip(results, stages, strict=True):
        assert isinstance(result, FeatureUnavailableError), repr(result)
        assert result.status_code == 503
        assert result.message == "Vision inference timed out"
        assert result.details == {
            "timeout_seconds": timeout_seconds,
            "stage": stage,
        }

    # A slow call is not a failed model load: no reload, no cached load error,
    # and the original successful shared load task remains the only one.
    assert load_calls == 1
    assert service._load_error is None
    assert service._model is not None
    assert service._load_task is load_task
    assert load_task.done()

    monkeypatch.setattr(service, "_image_embedding_sync", lambda _image: [0.4, 0.5])
    monkeypatch.setattr(service, "_text_embedding_sync", lambda _text: [0.6])
    monkeypatch.setattr(service, "_predict_tags_sync", lambda _image, _c: ["手机"])
    assert await service.image_embedding(b"image") == [0.4, 0.5]
    assert await service.text_embedding("相机") == [0.6]
    assert await service.predict_tags(b"image", ["相机", "手机"]) == ["手机"]
    assert load_calls == 1
    assert service._load_error is None
    assert service._load_task is load_task
