"""Shared plumbing for the perf harness.

``seed_loadtest.py`` writes ``.perf/<run>/tokens.json`` containing credentials
**and** the base URL the tokens were generated for.  These helpers make every
harness script fail with an actionable message (instead of a raw
``httpx.ConnectError`` traceback or an opaque ``401``) when:

* no seed file exists yet;
* the API is not running, or moved to another port (``--base-url``);
* the database/``SECRET_KEY`` changed, so seed tokens are stale.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

#: The port the app and ``docker compose`` publish by default.
DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def newest_tokens_file(root: str | Path = ".perf") -> Path | None:
    """Newest ``tokens.json`` written by ``seed_loadtest.py`` (or ``None``)."""

    candidates = list(Path(root).glob("*/tokens.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_tokens(path: str | Path | None) -> tuple[dict[str, Any], Path]:
    """Read a seed file, defaulting to the newest one under ``.perf/``."""

    if path is None:
        file = newest_tokens_file()
        if file is None:
            raise SystemExit(
                "no tokens.json under .perf/ - seed the load test first:\n"
                "  python scripts/perf/seed_loadtest.py --buyers 120 --stock 5"
            )
    else:
        file = Path(path)
        if not file.is_file():
            raise SystemExit(
                f"tokens file not found: {file}\n"
                "  python scripts/perf/seed_loadtest.py --buyers 120 --stock 5"
            )

    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("buyers"):
        raise SystemExit(f"{file} is not a seed_loadtest tokens file (missing 'buyers')")
    return data, file


def resolve_base_url(cli_value: str | None, data: dict[str, Any]) -> str:
    """Explicit ``--base-url`` > URL recorded at seed time > localhost:8000."""

    value = cli_value or str(data.get("base_url") or DEFAULT_BASE_URL)
    return value.rstrip("/")


async def preflight(client: httpx.AsyncClient, base_url: str, token: str | None) -> None:
    """Verify the API is reachable and the token still belongs to a real user."""

    try:
        live = await client.get(f"{base_url}/health/live", timeout=10.0)
    except httpx.HTTPError as exc:
        raise SystemExit(
            f"cannot reach {base_url} ({type(exc).__name__}: {exc}).\n"
            "Start the API (e.g. `docker compose up -d`) or pass "
            "--base-url http://127.0.0.1:<port>."
        ) from exc
    if live.status_code != 200:
        raise SystemExit(f"{base_url}/health/live -> HTTP {live.status_code}")

    if token is None:
        return
    me = await client.get(
        f"{base_url}/users/me",
        headers={"Authorization": f"Bearer {token}"},
        timeout=10.0,
    )
    if me.status_code == 401:
        raise SystemExit(
            f"seeded token rejected by {base_url} (HTTP 401 /users/me).\n"
            "The API uses a different SECRET_KEY, or the database was reset. "
            "Re-seed against this environment:\n"
            "  python scripts/perf/seed_loadtest.py --buyers 120 --stock 5"
        )
    if me.status_code != 200:
        raise SystemExit(f"{base_url}/users/me -> HTTP {me.status_code}: {me.text[:200]}")
