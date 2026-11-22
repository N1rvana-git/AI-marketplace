"""CORS contract for browser-readable headers.

Browsers only expose a small safelist of response headers to JavaScript; every
other header (``Retry-After`` included) must be named in
``Access-Control-Expose-Headers`` or ``Axios`` sees ``undefined``.  This test
pins the behaviour on the actual 429 path, not just the middleware config.
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient

ORIGIN = "http://localhost:5173"


@pytest.mark.asyncio
async def test_cors_exposes_retry_after_on_429(client: AsyncClient) -> None:
    headers = {"Origin": ORIGIN}
    response = None
    for _ in range(31):  # /items/search-by-text allows 30 requests / minute / client
        response = await client.post(
            "/items/search-by-text", json={"query_text": "x"}, headers=headers
        )

    assert response is not None
    assert response.status_code == 429
    assert response.headers["Retry-After"].isdigit()
    assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
    assert "retry-after" in response.headers["Access-Control-Expose-Headers"].lower()


@pytest.mark.asyncio
async def test_sse_preflight_allows_every_stream_header(client: AsyncClient) -> None:
    requested = [
        "authorization",
        "content-type",
        "accept",
        "x-idempotency-key",
        "x-thread-id",
        "last-event-id",
    ]
    response = await client.options(
        "/items/ai/agent/stream",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": ",".join(requested),
        },
    )

    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
    allowed = response.headers["Access-Control-Allow-Headers"].lower()
    assert all(header in allowed for header in requested)
