"""File storage adapters.

Highlights vs. the previous implementation:

* filenames are generated (uuid4) - the user-supplied name never touches the
  filesystem, which removes the path-traversal risk of ``f"uploads/{filename}"``;
* extension + magic-byte validation and a hard byte limit;
* the validated bytes are returned with the ``StoredImage`` so callers (upload,
  analyze) never have to read the upload stream a second time - reading a 10 MiB
  photo twice doubles peak memory for no benefit;
* blocking disk I/O is pushed to a thread (``asyncio.to_thread``) so it cannot
  stall the event loop;
* the storage backend is a strategy behind a Protocol, so moving to object
  storage is a config change, not a rewrite.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from fastapi import UploadFile

from src.app.core.config import Settings
from src.app.core.exceptions import (
    BusinessRuleViolation,
    FeatureUnavailableError,
    PayloadTooLargeError,
)
from src.app.core.logging import get_logger

logger = get_logger(__name__)

#: Magic bytes for the formats we accept.  ``webp`` is deliberately **not** a
#: simple prefix: a RIFF container can carry WAV/AVI payloads (``RIFF....WAVE``),
#: so it is validated separately by ``_looks_like_image``.
_IMAGE_MAGIC = {
    "jpg": (b"\xff\xd8\xff",),
    "jpeg": (b"\xff\xd8\xff",),
    "png": (b"\x89PNG\r\n\x1a\n",),
    "gif": (b"GIF87a", b"GIF89a"),
}

#: Bytes 0..3 and 8..11 of a real WebP file: ``RIFF`` + 4-byte size + ``WEBP``.
_RIFF_MAGIC = b"RIFF"
_WEBP_FORM = b"WEBP"
_WEBP_HEADER_LEN = 12


@dataclass(frozen=True)
class StoredImage:
    filename: str
    url: str
    size: int
    content_type: str
    #: The exact bytes that were validated and written.  Excluded from ``repr``
    #: so a 10 MiB photo never lands in a log line by accident.
    content: bytes = field(default=b"", repr=False, compare=False)


class StorageProvider(Protocol):
    async def save(self, upload: UploadFile, *, prefix: str = "items") -> StoredImage: ...

    async def save_bytes(
        self, data: bytes, *, extension: str, prefix: str = "items"
    ) -> StoredImage: ...


def _extension(filename: str | None) -> str:
    if not filename or "." not in filename:
        return ""
    return filename.rsplit(".", 1)[-1].lower()


class LocalStorage:
    """Store files on the local volume and serve them via ``/uploads``."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = settings.upload_dir
        self.root.mkdir(parents=True, exist_ok=True)

    async def save(self, upload: UploadFile, *, prefix: str = "items") -> StoredImage:
        extension = _extension(upload.filename)
        _ensure_extension_allowed(extension, self.settings)
        # Single read: bounded by MAX_UPLOAD_BYTES + 1 so an attacker cannot make
        # us buffer an unbounded stream just to discover it is too large.
        data = await upload.read(self.settings.MAX_UPLOAD_BYTES + 1)
        return await self.save_bytes(
            data,
            extension=extension,
            prefix=prefix,
            content_type=upload.content_type,
        )

    async def save_bytes(
        self,
        data: bytes,
        *,
        extension: str,
        prefix: str = "items",
        content_type: str | None = None,
    ) -> StoredImage:
        extension = extension.lower().lstrip(".")
        _ensure_extension_allowed(extension, self.settings)
        if len(data) > self.settings.MAX_UPLOAD_BYTES:
            raise PayloadTooLargeError(
                f"Image exceeds {self.settings.MAX_UPLOAD_BYTES} bytes",
                details={"max_bytes": self.settings.MAX_UPLOAD_BYTES},
            )
        if not data:
            raise BusinessRuleViolation("Uploaded file is empty")
        if not _looks_like_image(data, extension):
            raise BusinessRuleViolation("File content does not match its extension")

        relative = Path(prefix) / uuid.uuid4().hex[:2] / f"{uuid.uuid4().hex}.{extension}"
        absolute = self.root / relative
        absolute.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(absolute.write_bytes, data)
        logger.info(
            "image stored",
            extra={"ctx_path": str(relative), "ctx_size": len(data), "ctx_extension": extension},
        )
        url = f"/uploads/{relative.as_posix()}"
        if self.settings.PUBLIC_BASE_URL:
            url = self.settings.PUBLIC_BASE_URL.rstrip("/") + url
        return StoredImage(
            filename=absolute.name,
            url=url,
            size=len(data),
            content_type=content_type or f"image/{extension}",
            content=data,
        )


class RemoteStorage:
    """Thin adapter for an internal upload gateway (S3/CDN in production).

    Disabled unless ``STORAGE_UPLOAD_URL`` is configured; pretending to upload
    (the old code returned a fabricated S3 URL) is worse than failing loudly.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.endpoint = getattr(settings, "STORAGE_UPLOAD_URL", "")

    async def save(self, upload: UploadFile, *, prefix: str = "items") -> StoredImage:
        if not self.endpoint:
            raise FeatureUnavailableError(
                "Remote storage is not configured (set STORAGE_UPLOAD_URL)"
            )
        raise FeatureUnavailableError("Remote storage adapter is not implemented in this build")

    async def save_bytes(
        self, data: bytes, *, extension: str, prefix: str = "items"
    ) -> StoredImage:
        if not self.endpoint:
            raise FeatureUnavailableError(
                "Remote storage is not configured (set STORAGE_UPLOAD_URL)"
            )
        raise FeatureUnavailableError("Remote storage adapter is not implemented in this build")


def build_storage(settings: Settings) -> StorageProvider:
    if settings.STORAGE_BACKEND == "cloud":
        return RemoteStorage(settings)
    return LocalStorage(settings)


def _ensure_extension_allowed(extension: str, settings: Settings) -> None:
    if extension not in settings.allowed_image_extensions:
        raise BusinessRuleViolation(
            "Unsupported image type",
            details={"allowed": sorted(settings.allowed_image_extensions)},
        )


def _looks_like_image(data: bytes, extension: str) -> bool:
    """Structural check of the declared extension against the real bytes.

    A bare ``data.startswith(b"RIFF")`` check accepted ``.wav``/``.avi`` files
    renamed to ``.webp`` (both are RIFF containers).  WebP additionally requires
    the ``WEBP`` form type at offset 8, so the whole 12-byte header is verified.
    """

    if extension == "webp":
        return (
            len(data) >= _WEBP_HEADER_LEN and data[:4] == _RIFF_MAGIC and data[8:12] == _WEBP_FORM
        )
    signatures = _IMAGE_MAGIC.get(extension, ())
    return any(data.startswith(signature) for signature in signatures)


__all__ = ["LocalStorage", "RemoteStorage", "StorageProvider", "StoredImage", "build_storage"]
