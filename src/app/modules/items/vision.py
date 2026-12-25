"""Lazy, async-friendly wrapper around the Chinese-CLIP vision model.

The previous module imported PyTorch + Transformers at import time, which meant
every API process downloaded/loaded ~600 MB *before serving traffic* (and tests
paid the same cost).  Here the model is loaded on first use by one shared
asyncio task whose blocking body runs in a worker thread; inference also runs
in worker threads so the event loop is never blocked.  Callers time out their
own wait without cancelling the shared cold load.
"""

from __future__ import annotations

import asyncio
import io
import threading
from collections.abc import Awaitable
from typing import Any, TypeVar

from src.app.core.config import Settings
from src.app.core.exceptions import FeatureUnavailableError, ValidationError
from src.app.core.logging import get_logger

logger = get_logger(__name__)

_COMMIT_SHA_HEX = frozenset("0123456789abcdef")
_T = TypeVar("_T")


def _is_commit_sha(value: str) -> bool:
    """True for a full 40-char git commit SHA (the only immutable HF revision)."""

    return len(value) == 40 and set(value.lower()) <= _COMMIT_SHA_HEX


class VisionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any | None = None
        self._processor: Any | None = None
        self._device: str = "cpu"
        self._lock = threading.Lock()
        self._load_error: str | None = None
        self._load_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------- loading
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.settings.VISION_ENABLED:
            raise FeatureUnavailableError("Vision features are disabled (VISION_ENABLED=false)")
        with self._lock:
            if self._model is not None:
                return
            if self._load_error is not None:
                raise FeatureUnavailableError(f"Vision model unavailable: {self._load_error}")
            try:
                import torch
                from transformers import ChineseCLIPModel, ChineseCLIPProcessor

                revision = self.settings.VISION_MODEL_REVISION
                if not _is_commit_sha(revision):
                    # Supply-chain hardening: a branch/tag can be moved upstream,
                    # a commit SHA cannot.  Warn loudly instead of failing, so a
                    # local/dev setup still works while production gets nudged.
                    logger.warning(
                        "VISION_MODEL_REVISION is not a commit SHA; "
                        "pin it in production to make model downloads immutable",
                        extra={"ctx_model": self.settings.VISION_MODEL, "ctx_revision": revision},
                    )
                processor = ChineseCLIPProcessor.from_pretrained(
                    self.settings.VISION_MODEL, revision=revision
                )
                model: Any = ChineseCLIPModel.from_pretrained(
                    self.settings.VISION_MODEL, revision=revision
                )
                model.eval()
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model.to(device)
                self._processor, self._model, self._device = processor, model, device
                logger.info(
                    "vision model loaded",
                    extra={"ctx_model": self.settings.VISION_MODEL, "ctx_device": device},
                )
            except Exception as exc:
                self._load_error = str(exc)[:300]
                logger.warning("vision model could not be loaded: %s", exc)
                raise FeatureUnavailableError(
                    "Vision model is not available in this deployment",
                    details={"reason": self._load_error},
                ) from exc

    # ----------------------------------------------------- async cold load
    def _handle_load_task_done(self, task: asyncio.Task[None]) -> None:
        """Always consume and record a shared load failure.

        The first caller may already have timed out and stopped awaiting the
        task, so without this callback a later failure could be reported as an
        unhandled task exception.  Awaiting the task still receives the same
        exception; retrieving it here only marks it as observed.
        """

        if task.cancelled():
            return
        exc = task.exception()
        if exc is None:
            return
        if self._load_error is None:
            self._load_error = (str(exc) or type(exc).__name__)[:300]
        logger.warning("vision model background load failed: %s", exc)

    def _get_or_start_load_task(self) -> asyncio.Task[None]:
        """Return the one shared cold-load task, creating it once on demand."""

        if self._load_task is None:
            task = asyncio.create_task(
                asyncio.to_thread(self._ensure_loaded),
                name="vision-model-cold-load",
            )
            self._load_task = task
            task.add_done_callback(self._handle_load_task_done)
        return self._load_task

    async def _await_model_loaded(self) -> None:
        """Wait for the shared model load under this caller's deadline.

        ``shield`` keeps a caller timeout from cancelling the only load
        attempt.  A timed-out waiter becomes a controlled 503 error; the load
        itself keeps running and publishes the model once it succeeds.
        """

        if self._model is not None:
            return
        if not self.settings.VISION_ENABLED:
            raise FeatureUnavailableError("Vision features are disabled (VISION_ENABLED=false)")
        if self._load_error is not None:
            raise FeatureUnavailableError(f"Vision model unavailable: {self._load_error}")

        task = self._get_or_start_load_task()
        try:
            await asyncio.wait_for(
                asyncio.shield(task),
                timeout=self.settings.VISION_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            raise FeatureUnavailableError(
                "Vision model load timed out",
                details={"timeout_seconds": self.settings.VISION_TIMEOUT_SECONDS},
            ) from exc
        except FeatureUnavailableError:
            raise
        except Exception as exc:
            reason = (str(exc) or type(exc).__name__)[:300]
            if self._load_error is None:
                self._load_error = reason
            raise FeatureUnavailableError(
                "Vision model is not available in this deployment",
                details={"reason": self._load_error},
            ) from exc

    # ----------------------------------------------------------- inference
    async def _await_inference(self, computation: Awaitable[_T], *, stage: str) -> _T:
        """Map only this inference wait's timeout to a controlled 503."""

        try:
            return await asyncio.wait_for(
                computation,
                timeout=self.settings.VISION_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            raise FeatureUnavailableError(
                "Vision inference timed out",
                details={
                    "timeout_seconds": self.settings.VISION_TIMEOUT_SECONDS,
                    "stage": stage,
                },
            ) from exc

    async def image_embedding(self, image_bytes: bytes) -> list[float]:
        self._validate_image(image_bytes)
        await self._await_model_loaded()
        return await self._await_inference(
            asyncio.to_thread(self._image_embedding_sync, image_bytes),
            stage="image_embedding",
        )

    async def text_embedding(self, text: str) -> list[float]:
        if not text.strip():
            raise ValidationError("Text must not be empty")
        await self._await_model_loaded()
        return await self._await_inference(
            asyncio.to_thread(self._text_embedding_sync, text),
            stage="text_embedding",
        )

    async def predict_tags(self, image_bytes: bytes, candidates: list[str]) -> list[str]:
        self._validate_image(image_bytes)
        await self._await_model_loaded()
        return await self._await_inference(
            asyncio.to_thread(self._predict_tags_sync, image_bytes, candidates),
            stage="predict_tags",
        )

    @property
    def available(self) -> bool:
        if not self.settings.VISION_ENABLED or self._load_error is not None:
            return False
        try:
            import torch  # noqa: F401  (capability probe)
            import transformers  # noqa: F401  (capability probe)
        except Exception:
            return False
        return True

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _validate_image(image_bytes: bytes) -> None:
        if not image_bytes:
            raise ValidationError("Image payload is empty")
        if len(image_bytes) > 10 * 1024 * 1024:
            raise ValidationError("Image payload is too large")

    def _image_embedding_sync(self, image_bytes: bytes) -> list[float]:
        # The async entry point awaited the shared load before scheduling this.
        processor, model = self._require_model()
        import torch
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(self._device)
        with torch.no_grad():
            features = model.get_image_features(**inputs)
        features = self._normalise(features)
        return list(features.squeeze().cpu().tolist())

    def _text_embedding_sync(self, text: str) -> list[float]:
        # The async entry point awaited the shared load before scheduling this.
        processor, model = self._require_model()
        import torch

        inputs = processor(text=[text], padding=True, return_tensors="pt").to(self._device)
        with torch.no_grad():
            features = model.get_text_features(**inputs)
        features = self._normalise(features)
        return list(features.squeeze().cpu().tolist())

    def _predict_tags_sync(self, image_bytes: bytes, candidates: list[str]) -> list[str]:
        # The async entry point awaited the shared load before scheduling this.
        processor, model = self._require_model()
        import torch
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        prompts = [f"一张{label}的照片" for label in candidates]
        image_inputs = processor(images=image, return_tensors="pt").to(self._device)
        text_inputs = processor(text=prompts, padding=True, return_tensors="pt").to(self._device)
        with torch.no_grad():
            image_features = self._normalise(model.get_image_features(**image_inputs))
            text_features = self._normalise(model.get_text_features(**text_inputs))
        logits = 100.0 * image_features @ text_features.T
        probabilities = logits.softmax(dim=1).cpu().numpy()[0]
        ranked = sorted(
            zip(candidates, probabilities, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [label for label, probability in ranked[:2] if probability > 0.1]

    def _require_model(self) -> tuple[Any, Any]:
        """Narrow the optional attributes after ``_ensure_loaded`` for mypy."""

        if self._processor is None or self._model is None:
            raise FeatureUnavailableError("Vision model is not loaded")
        return self._processor, self._model

    @staticmethod
    def _normalise(features: Any) -> Any:
        # Some transformers versions return a model-output object instead of a tensor.
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        elif hasattr(features, "last_hidden_state"):
            features = features.last_hidden_state[:, 0, :]
        return features / features.norm(p=2, dim=-1, keepdim=True)


__all__ = ["VisionService"]
