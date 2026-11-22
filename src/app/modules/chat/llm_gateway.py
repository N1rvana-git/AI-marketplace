"""Async LLM gateway: one shared connection pool, hard timeouts, bounded retry.

Why not the vendor SDKs: ``zhipuai`` exposes only a sync client and the old code
called it from ``async def`` handlers, blocking the event loop per request.  The
OpenAI-compatible HTTP API is simple enough to speak directly with ``httpx``,
which gives us exactly the controls the PDF asks for:

* a semaphore sized for the upstream quota (backpressure, not retry storms);
* explicit connect/read/write/pool timeouts;
* bounded exponential backoff on 429/5xx/connection errors, but only while no
  token has been emitted yet (retrying a half-stream would duplicate output);
* cancellation support (stop billing tokens when the client goes away);
* stable prompt ordering so provider-side prefix caching can hit.
"""

from __future__ import annotations

import asyncio
import html
import json
import re
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from src.app.core.config import Settings
from src.app.core.exceptions import DependencyUnavailableError
from src.app.core.http import HttpClientPool
from src.app.core.logging import get_logger

logger = get_logger(__name__)

EventType = Literal["text", "tool_calls", "usage", "done", "error"]

_RETRYABLE_TRANSPORT = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
    httpx.PoolTimeout,
)


class _RetryableUpstream(Exception):
    def __init__(self, message: str, *, status_code: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class StreamEvent:
    type: EventType
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] | None = None
    error: str = ""


# --------------------------------------------------------------------------- #
# DeepSeek DSML tool-call markup (provider fallback)
# --------------------------------------------------------------------------- #
# Some OpenAI-compatible providers (notably DeepSeek web/harness builds) put
# tool calls in ``delta.content`` instead of ``delta.tool_calls``, wrapped in a
# proprietary DSML grammar:
#
#   <｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name="search_items">
#     <｜｜DSML｜｜ parameter name="query" string="true">键盘</｜｜DSML｜｜ parameter>
#   </｜｜DSML｜｜ invoke> </｜｜DSML｜｜ calls>
#
# Without this fallback the markup is streamed to the user verbatim and the
# tool never runs.  The parser accepts single- and double-pipe variants because
# different harness versions emit both.
_DSML_PIPE = r"[｜|]{1,2}"
_DSML_CALLS_OPEN = re.compile(
    rf"<{_DSML_PIPE}DSML{_DSML_PIPE}\s*(?:tool_calls|function_calls|calls)\s*>",
    re.IGNORECASE,
)
_DSML_CALLS_CLOSE = re.compile(
    rf"</{_DSML_PIPE}DSML{_DSML_PIPE}\s*(?:tool_calls|function_calls|calls)\s*>",
    re.IGNORECASE,
)
_DSML_INVOKE = re.compile(
    rf"<{_DSML_PIPE}DSML{_DSML_PIPE}\s*invoke\s+name=\"([^\"]+)\"[^>]*>(.*?)"
    rf"</{_DSML_PIPE}DSML{_DSML_PIPE}\s*invoke\s*>",
    re.IGNORECASE | re.DOTALL,
)
_DSML_PARAMETER = re.compile(
    rf"<{_DSML_PIPE}DSML{_DSML_PIPE}\s*parameter\s+name=\"([^\"]+)\"([^>]*)>(.*?)"
    rf"</{_DSML_PIPE}DSML{_DSML_PIPE}\s*parameter\s*>",
    re.IGNORECASE | re.DOTALL,
)
_DSML_NON_STRING = re.compile(r"string\s*=\s*[\"']?false", re.IGNORECASE)
_DSML_START_WORDS = ("DSML", "DSMLCALLS", "DSMLTOOLCALLS", "DSMLFUNCTIONCALLS")


def _partial_dsml_start(text: str) -> int | None:
    """Index of a trailing fragment that may still become a DSML opening tag."""

    index = text.rfind("<")
    if index < 0:
        return None
    compact = re.sub(r"[｜|\s]", "", text[index + 1 :]).upper()
    if not compact or any(word.startswith(compact) for word in _DSML_START_WORDS):
        return index
    return None


def _parse_dsml_calls(block: str) -> list[tuple[str, str]]:
    """Return ``(tool_name, arguments_json)`` pairs from one DSML block."""

    parsed: list[tuple[str, str]] = []
    for invoke in _DSML_INVOKE.finditer(block):
        name = html.unescape(invoke.group(1)).strip()
        if not name:
            continue
        arguments: dict[str, Any] = {}
        for parameter in _DSML_PARAMETER.finditer(invoke.group(2)):
            key = html.unescape(parameter.group(1)).strip()
            raw = html.unescape(parameter.group(3))
            if _DSML_NON_STRING.search(parameter.group(2)):
                try:
                    arguments[key] = json.loads(raw)
                except json.JSONDecodeError:
                    arguments[key] = raw
            else:
                arguments[key] = raw
        parsed.append((name, json.dumps(arguments, ensure_ascii=False, default=str)))
    return parsed


class _DsmlStreamFilter:
    """Strip DSML markup from streamed text and collect the embedded calls.

    Text is emitted as soon as it cannot be part of a DSML marker; once an
    opening ``calls`` tag is seen the whole block is buffered until its closing
    tag, so partially arrived markers never leak to the browser.
    """

    def __init__(self) -> None:
        self._pending = ""
        self._block = ""
        self._inside_calls = False
        self.calls: list[ToolCall] = []

    def feed(self, text: str) -> str:
        self._pending += text
        output: list[str] = []
        while True:
            if not self._inside_calls:
                opening = _DSML_CALLS_OPEN.search(self._pending)
                if opening is not None:
                    output.append(self._pending[: opening.start()])
                    self._pending = self._pending[opening.end() :]
                    self._block = ""
                    self._inside_calls = True
                    continue
                hold = _partial_dsml_start(self._pending)
                if hold is not None:
                    output.append(self._pending[:hold])
                    self._pending = self._pending[hold:]
                else:
                    output.append(self._pending)
                    self._pending = ""
                break

            # The closing tag can itself be split across *many* chunks (down to
            # one character per SSE delta).  It must therefore be searched in
            # the whole buffered block, not only in the freshly arrived
            # fragment - a fragment never contains a complete tag, so the old
            # code buffered the block forever and dropped the trailing answer.
            self._block += self._pending
            self._pending = ""
            closing = _DSML_CALLS_CLOSE.search(self._block)
            if closing is None:
                break
            block = self._block[: closing.start()]
            self._pending = self._block[closing.end() :]
            self._block = ""
            self._inside_calls = False
            self._append_calls(block)
            # Text (or another call block) after the close tag is normal output.
            continue

        return "".join(output)

    def finish(self) -> str:
        """Flush safe text; drop an unterminated DSML block (never leak it)."""

        leftover = self._block + self._pending if self._inside_calls else self._pending
        if "DSML" in leftover.upper():
            # A truncated block can still contain complete invoke elements.
            self._append_calls(leftover)
            logger.warning("dropped unterminated DSML markup (%d chars)", len(leftover))
            return ""
        if self._inside_calls:
            return ""
        if _partial_dsml_start(leftover) is not None:
            return ""
        return leftover

    def _append_calls(self, block: str) -> None:
        for name, arguments in _parse_dsml_calls(block):
            self.calls.append(
                ToolCall(
                    id=f"call_dsml_{len(self.calls)}",
                    name=name,
                    arguments=arguments,
                )
            )


def parse_dsml_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Extract DSML calls from a complete (non-streamed) assistant message.

    Used by runtimes that receive the whole message instead of SSE deltas.
    Returns the text with markup removed plus the calls in order.
    """

    if "DSML" not in text.upper():
        return text, []
    stream_filter = _DsmlStreamFilter()
    safe_text = stream_filter.feed(text) + stream_filter.finish()
    return safe_text, stream_filter.calls


class LLMGateway:
    def __init__(self, settings: Settings, http_pool: HttpClientPool) -> None:
        self.settings = settings
        self.http_pool = http_pool
        self._semaphore = asyncio.Semaphore(settings.LLM_MAX_CONCURRENCY)

    @property
    def configured(self) -> bool:
        return bool(self.settings.chat_api_key)

    def _client(self) -> httpx.AsyncClient:
        if not self.configured:
            raise DependencyUnavailableError(
                "LLM gateway is not configured (set CHAT_API_KEY or API_KEY)"
            )
        return self.http_pool.client(
            "llm",
            base_url=self.settings.CHAT_BASE_URL,
            headers={
                "Authorization": f"Bearer {self.settings.chat_api_key}",
                "Content-Type": "application/json",
            },
            read_timeout=self.settings.LLM_TIMEOUT_SECONDS,
        )

    async def stream_chat(
        self,
        messages: Iterable[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        cancel_event: Any | None = None,
        temperature: float = 0.1,
    ) -> AsyncIterator[StreamEvent]:
        """Yield text deltas and, at the end, any tool calls the model made."""

        payload: dict[str, Any] = {
            "model": self.settings.CHAT_MODEL,
            "messages": list(messages),
            "stream": True,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        client = self._client()
        timeout = httpx.Timeout(
            connect=self.settings.HTTP_CONNECT_TIMEOUT,
            read=self.settings.LLM_TIMEOUT_SECONDS,
            write=self.settings.HTTP_WRITE_TIMEOUT,
            pool=self.settings.HTTP_POOL_TIMEOUT,
        )
        attempts = max(1, self.settings.LLM_MAX_RETRIES)
        emitted = False

        async with self._semaphore:
            for attempt in range(1, attempts + 1):
                try:
                    async with client.stream(
                        "POST", "/chat/completions", json=payload, timeout=timeout
                    ) as response:
                        if response.status_code == 429 or response.status_code >= 500:
                            body = (await response.aread()).decode("utf-8", "replace")[:300]
                            raise _RetryableUpstream(
                                f"upstream status {response.status_code}: {body}",
                                status_code=response.status_code,
                            )
                        if response.status_code >= 400:
                            body = (await response.aread()).decode("utf-8", "replace")[:500]
                            raise DependencyUnavailableError(
                                "LLM upstream rejected the request",
                                details={"status_code": response.status_code, "body": body},
                            )
                        async for event in self._parse_sse(response, cancel_event=cancel_event):
                            emitted = True
                            yield event
                        return
                except asyncio.CancelledError:
                    raise
                except DependencyUnavailableError:
                    raise
                except (_RetryableUpstream, *_RETRYABLE_TRANSPORT) as exc:
                    if emitted or attempt >= attempts:
                        raise DependencyUnavailableError(
                            f"LLM upstream unavailable after {attempt} attempt(s): {exc}"
                        ) from exc
                    delay = min(8.0, self.settings.LLM_RETRY_BASE_DELAY * (2 ** (attempt - 1)))
                    logger.warning(
                        "llm retry",
                        extra={
                            "ctx_attempt": attempt,
                            "ctx_delay": round(delay, 2),
                            "ctx_error": str(exc)[:200],
                        },
                    )
                    await asyncio.sleep(delay)
                except httpx.HTTPError as exc:
                    raise DependencyUnavailableError(f"LLM transport error: {exc}") from exc

    async def _parse_sse(
        self, response: httpx.Response, *, cancel_event: Any | None
    ) -> AsyncIterator[StreamEvent]:
        tool_calls: dict[int, dict[str, str]] = {}
        usage: dict[str, Any] | None = None
        emitted_text = False
        finish_reason: str | None = None
        dsml = _DsmlStreamFilter()

        async for line in response.aiter_lines():
            if cancel_event is not None and cancel_event.is_set():
                logger.info("llm stream cancelled by caller")
                break
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue

            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            finish_reason = choices[0].get("finish_reason") or finish_reason
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                safe_text = dsml.feed(str(content))
                if safe_text:
                    emitted_text = True
                    yield StreamEvent(type="text", text=safe_text)
            for call in delta.get("tool_calls") or []:
                index = int(call.get("index", 0))
                slot = tool_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                if call.get("id"):
                    slot["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    slot["name"] = function["name"]
                if function.get("arguments"):
                    slot["arguments"] += function["arguments"]

        tail = dsml.finish()
        if tail:
            emitted_text = True
            yield StreamEvent(type="text", text=tail)

        aggregated = [
            ToolCall(
                id=slot["id"] or f"call_{index}",
                name=slot["name"],
                arguments=slot["arguments"] or "{}",
            )
            for index, slot in sorted(tool_calls.items())
        ]
        if not aggregated:
            # Text-borne DSML is a fallback for providers that do not populate
            # ``delta.tool_calls``.  When the provider already sent structured
            # calls, a textual copy would execute the same tool twice.
            aggregated.extend(dsml.calls)
        if aggregated:
            yield StreamEvent(type="tool_calls", tool_calls=aggregated)
        if usage:
            yield StreamEvent(type="usage", usage=usage)
        if not emitted_text and not aggregated:
            yield StreamEvent(type="done", error=str(finish_reason or ""))


def healthcheck(gateway: LLMGateway) -> None:
    """Cheap readiness probe: validates configuration only (no quota burn)."""

    if not gateway.configured:
        raise DependencyUnavailableError("LLM gateway is not configured")


__all__ = [
    "LLMGateway",
    "StreamEvent",
    "ToolCall",
    "healthcheck",
    "parse_dsml_tool_calls",
]
