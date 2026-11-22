"""Contracts the Vue frontend (``D:\\Projects-practice\\Vue``) relies on.

These tests pin the three integration traps that are easy to regress:

* ``GET /health/ready`` must answer **HTTP 503** with a *complete*
  ``ReadinessResponse`` body when degraded - the UI allow-lists 200/503 and
  parses the body directly instead of treating 503 as an error.
* Deleting a listing referenced by an order (``orders.item_id`` is
  ``ON DELETE RESTRICT``) must return a **409** with a human-readable
  ``error.message``; the UI shows that message verbatim in the delete dialog and
  above the table.
* ``POST /items/analyze-upload`` must return **200 + image_url** even with the
  vision model disabled (``suggested_tags=[]``); editing an existing listing uses
  ``POST /items/upload-image`` and its differently named ``url`` field.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from tests.conftest import create_listing

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


# --------------------------------------------------------------------------- #
# 1. Readiness: 503 must still carry the full JSON body
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_readiness_degrades_to_503_with_valid_body(
    client: AsyncClient, started_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = started_app.state.container.database

    async def _unreachable(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("database is down")

    monkeypatch.setattr(database, "ping", _unreachable)

    response = await client.get("/health/ready")

    assert response.status_code == 503, response.text
    body = response.json()
    assert body["status"] == "degraded"
    assert body["version"]
    assert body["environment"]
    assert body["timestamp"]
    assert isinstance(body["checks"], list) and body["checks"], "degraded body must list checks"
    failing = {check["name"] for check in body["checks"] if not check["ok"]}
    assert "database" in failing
    for check in body["checks"]:
        assert set(check) == {"name", "ok", "latency_ms", "detail"}


# --------------------------------------------------------------------------- #
# 2. Deleting a listing that has orders -> 409 + readable message
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_delete_item_with_orders_returns_readable_409(
    client: AsyncClient, auth_headers: dict[str, str], second_user_headers: dict[str, str]
) -> None:
    created = await create_listing(client, auth_headers, price=88.0, inventory=2)
    bought = await client.post(f"/items/{created['id']}/buy", headers=second_user_headers)
    assert bought.status_code == 200, bought.text

    response = await client.delete(f"/items/{created['id']}", headers=auth_headers)

    assert response.status_code == 409, response.text
    body = response.json()
    # The Vue ApiError reads `error.message` first and `detail` as the fallback.
    assert body["error"]["code"] == "ITEM_HAS_ORDERS"
    assert "订单" in body["error"]["message"]
    assert body["detail"] == body["error"]["message"]
    assert body["error"]["trace_id"]

    # The listing must still exist after the refused delete.
    assert (await client.get(f"/items/{created['id']}")).status_code == 200


@pytest.mark.asyncio
async def test_delete_item_without_orders_still_returns_204(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    created = await create_listing(client, auth_headers)

    response = await client.delete(f"/items/{created['id']}", headers=auth_headers)

    assert response.status_code == 204, response.text
    assert (await client.get(f"/items/{created['id']}")).status_code == 404


# --------------------------------------------------------------------------- #
# 3. analyze-upload falls back cleanly; upload-image keeps its own field names
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_analyze_upload_returns_200_and_image_url_without_vision(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.post(
        "/items/analyze-upload",
        files={"file": ("photo.png", PNG_BYTES, "image/png")},
        headers=auth_headers,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["image_url"].startswith("/uploads/analyze/")
    assert body["suggested_tags"] == []
    assert body["suggested_title"] == ""
    assert body["message"]


@pytest.mark.asyncio
async def test_upload_image_uses_url_field_for_edit_flow(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    response = await client.post(
        "/items/upload-image",
        files={"file": ("photo.png", PNG_BYTES, "image/png")},
        headers=auth_headers,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["url"].startswith("/uploads/items/")
    assert "image_url" not in body
    assert body["image_embedding"] is None  # vision disabled in tests


@pytest.mark.asyncio
async def test_photo_above_json_body_limit_still_uploads(
    client: AsyncClient, auth_headers: dict[str, str]
) -> None:
    """The UI promises 10 MB photos; the 1 MiB JSON cap must not reject them."""

    photo = PNG_BYTES + b"\x00" * (2 * 1024 * 1024)  # ~2 MiB, below MAX_UPLOAD_BYTES
    response = await client.post(
        "/items/upload-image",
        files={"file": ("photo.png", photo, "image/png")},
        headers=auth_headers,
    )

    assert response.status_code == 200, response.text
    assert response.json()["url"].startswith("/uploads/items/")


@pytest.mark.asyncio
async def test_analyze_upload_requires_authentication(client: AsyncClient) -> None:
    response = await client.post(
        "/items/analyze-upload", files={"file": ("photo.png", PNG_BYTES, "image/png")}
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"
