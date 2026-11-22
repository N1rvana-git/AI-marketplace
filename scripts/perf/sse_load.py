"""Open N concurrent SSE streams and measure time-to-first-token + completion.

Locust is excellent for short request/response load, but SSE is a long-lived
stream; this harness starts every request from a common barrier and records:

* HTTP status / error events / number of token frames;
* time-to-first-token (TTFT) and total stream duration;
* the observed maximum number of simultaneously open streams.

Workflow (seed once, then run as many times as needed):

    python scripts/perf/seed_loadtest.py --buyers 60 --stock 5
    python scripts/perf/sse_load.py --streams 50

The token file stores the URL it was seeded for; override it when the API runs
elsewhere (``--base-url http://127.0.0.1:8124``) or when no seed file exists yet.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx
from _common import load_tokens, preflight, resolve_base_url


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100) * len(ordered) + 0.5) - 1))
    return ordered[index]


def _max_concurrency(intervals: list[tuple[float, float]]) -> int:
    points: list[tuple[float, int]] = []
    for start, end in intervals:
        points.append((start, 1))
        points.append((end, -1))
    points.sort(key=lambda item: (item[0], -item[1]))
    running = peak = 0
    for _ts, delta in points:
        running += delta
        peak = max(peak, running)
    return peak


def _error_code(body: bytes) -> str | None:
    """Extract ``error.code`` from the API error envelope (never raises)."""

    try:
        payload = json.loads(body.decode("utf-8", "replace") or "{}")
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        return str(code) if code else None
    return None


async def _stream(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    token: str,
    run_id: str,
    index: int,
    barrier: asyncio.Event,
    results: list[dict[str, object]],
) -> None:
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Idempotency-Key": f"perf-{run_id}-sse-{index}",
        "X-Thread-ID": f"perf-{run_id}-sse-{index}",
    }
    await barrier.wait()
    started = time.perf_counter()
    first_token: float | None = None
    tokens = 0
    error: str | None = None
    error_code: str | None = None
    trace_id: str | None = None
    status = 0
    try:
        async with client.stream(
            "POST",
            f"{base_url}/items/ai/agent/stream",
            json={"message": "你好，推荐一台相机"},
            headers=headers,
            timeout=httpx.Timeout(60.0, connect=10.0),
        ) as response:
            status = response.status_code
            trace_id = response.headers.get("x-trace-id")
            if status != 200:
                # The body carries the structured error envelope
                # (``error.code``/``error.trace_id``); read it before closing.
                body = await response.aread()
                error_code = _error_code(body)
                error = f"HTTP {status}" + (f" {error_code}" if error_code else "")
            else:
                current_event = ""
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        current_event = line[7:].strip()
                        if current_event == "error":
                            error = "event:error"
                        elif current_event == "token":
                            tokens += 1
                            if first_token is None:
                                first_token = time.perf_counter() - started
                        elif current_event == "done":
                            break
                    elif line.startswith("data: ") and current_event == "error":
                        try:
                            payload = json.loads(line[6:])
                        except ValueError:
                            payload = {}
                        if isinstance(payload, dict):
                            code = payload.get("code") or (
                                payload.get("error", {}).get("code")
                                if isinstance(payload.get("error"), dict)
                                else None
                            )
                            if code:
                                error_code = str(code)
                                error = f"event:error {error_code}"
                            trace_id = trace_id or (
                                str(payload.get("trace_id"))
                                if payload.get("trace_id")
                                else None
                            )
    except Exception as exc:  # recorded as a failed stream
        error = f"{type(exc).__name__}: {exc}"
    finished = time.perf_counter()
    results.append(
        {
            "index": index,
            "status": status,
            "tokens": tokens,
            "ttft": first_token if first_token is not None else 0.0,
            "duration": finished - started,
            "error": error,
            "error_code": error_code,
            "trace_id": trace_id,
            "started": started,
            "finished": finished,
        }
    )


async def run(
    streams: int,
    data: dict[str, Any],
    base_url: str,
    output: Path | None,
) -> dict[str, object]:
    buyers = list(data["buyers"])[:streams]
    if len(buyers) < streams:
        raise SystemExit(
            f"need {streams} buyer tokens, found {len(buyers)}; "
            "re-seed with a larger --buyers value"
        )

    run_id = str(data["run_id"])
    limits = httpx.Limits(max_connections=streams + 10, max_keepalive_connections=streams)
    # trust_env=False: Windows registry proxy settings must not intercept a
    # localhost load test (it would add seconds of latency or return 502).
    async with httpx.AsyncClient(limits=limits, timeout=120.0, trust_env=False) as client:
        # Fail with an actionable message (wrong port / stale token / API down)
        # before opening hundreds of streams and printing a wall of tracebacks.
        await preflight(client, base_url, buyers[0])
        # Warm the pool first: opening dozens of loopback connections on Windows
        # costs ~20ms each, which is unrelated to SSE handling.
        await asyncio.gather(*[client.get(f"{base_url}/health/live") for _ in range(streams)])
        barrier = asyncio.Event()
        results: list[dict[str, object]] = []
        tasks = [
            asyncio.create_task(
                _stream(
                    client,
                    base_url=base_url,
                    token=buyers[index],
                    run_id=run_id,
                    index=index,
                    barrier=barrier,
                    results=results,
                )
            )
            for index in range(streams)
        ]
        await asyncio.sleep(0.2)
        wall_start = time.perf_counter()
        barrier.set()
        await asyncio.gather(*tasks)
        wall_end = time.perf_counter()

    ok = [item for item in results if item["error"] is None and int(item["status"]) == 200]
    failed = [
        item
        for item in results
        if item["error"] is not None or int(item["status"]) != 200
    ]
    ttfts = [float(item["ttft"]) for item in ok if float(item["ttft"]) > 0]
    durations = [float(item["duration"]) for item in ok]
    intervals = [(float(item["started"]), float(item["finished"])) for item in results]

    error_counts: dict[str, int] = {}
    for item in failed:
        key = str(item["error"] or f"HTTP {item['status']}")
        if item.get("error_code"):
            key = f"{key} [{item['error_code']}]"
        error_counts[key] = error_counts.get(key, 0) + 1
    failure_samples = [
        {
            "index": item["index"],
            "status": item["status"],
            "error": item["error"],
            "error_code": item.get("error_code"),
            "trace_id": item.get("trace_id"),
        }
        for item in failed[:3]
    ]

    summary = {
        "run_id": run_id,
        "base_url": base_url,
        "streams_requested": streams,
        "streams_ok": len(ok),
        "streams_failed": len(failed),
        "error_counts": error_counts,
        "failure_samples": failure_samples,
        "errors": sorted({str(item["error"]) for item in failed}),
        "tokens_total": sum(int(item["tokens"]) for item in ok),
        "ttft_ms": {
            "p50": round(_percentile(ttfts, 50) * 1000, 1),
            "p95": round(_percentile(ttfts, 95) * 1000, 1),
            "p99": round(_percentile(ttfts, 99) * 1000, 1),
            "max": round(max(ttfts) * 1000, 1) if ttfts else 0.0,
        },
        "duration_ms": {
            "p50": round(_percentile(durations, 50) * 1000, 1),
            "p95": round(_percentile(durations, 95) * 1000, 1),
            "p99": round(_percentile(durations, 99) * 1000, 1),
        },
        "max_observed_concurrency": _max_concurrency(intervals),
        "wall_seconds": round(wall_end - wall_start, 3),
        "streams_per_second": round(streams / max(wall_end - wall_start, 1e-9), 2),
        "duration_stdev_ms": round(statistics.pstdev(durations) * 1000, 1) if durations else 0.0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({"summary": summary, "streams": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent SSE load harness")
    parser.add_argument("--streams", type=int, default=50)
    parser.add_argument(
        "--tokens", default=None, help="tokens.json path (default: newest under .perf)"
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="API base URL (default: the URL recorded by seed_loadtest.py)",
    )
    parser.add_argument("--out", default=None, help="result JSON path")
    args = parser.parse_args()

    data, tokens_path = load_tokens(args.tokens)
    base_url = resolve_base_url(args.base_url, data)
    output = Path(args.out) if args.out else tokens_path.parent / "sse_results.json"
    asyncio.run(run(args.streams, data, base_url, output))


if __name__ == "__main__":
    main()
