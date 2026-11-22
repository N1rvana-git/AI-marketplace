"""Agent tool registry.

Every tool:

* opens its **own** short-lived database session (no request session is pinned
  for the duration of an LLM turn - the PDF's "法则 1");
* has an explicit Pydantic-style JSON schema so the model cannot invent
  parameters;
* returns compact text, truncated to keep the context window (and the token
  bill) bounded, instead of dumping whole RAG documents;
* raises ``ApprovalRequiredError`` out to the runtime when a human decision is
  needed, so the runtime can suspend the workflow instead of silently failing.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.app.core.config import Settings
from src.app.core.exceptions import AppError, ApprovalRequiredError, FeatureUnavailableError
from src.app.modules.chat.scraper import ScraperUnavailable, search_market_price
from src.app.modules.items import service as items_service
from src.app.modules.knowledge import service as knowledge_service
from src.app.modules.orders import repository as orders_repository
from src.app.modules.orders import service as orders_service
from src.app.modules.users.models import UserModel

logger = logging.getLogger(__name__)

_MAX_TOOL_CHARS = 1600


@dataclass(frozen=True)
class ToolDeps:
    settings: Settings
    database: Any  # src.app.core.database.Database
    embeddings: Any
    vision: Any
    dispatcher: Any


@dataclass(frozen=True)
class ToolContext:
    deps: ToolDeps
    user_id: int
    thread_id: str
    tool_call_id: str


ToolHandler = Callable[..., Awaitable[str]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler


# --------------------------------------------------------------------------- #
# Untrusted text
# --------------------------------------------------------------------------- #
#: Marker syntax used by chat templates to fake a role/control boundary
#: (``<|im_start|>``, the full-width ``<｜DSML｜ ...>`` variant of some
#: providers, ...).  A marketplace title has no legitimate reason to contain it.
_FAKE_CONTROL_MARKER = re.compile(r"<[^<>]*(?:[|｜]|DSML)[^<>]*>", re.IGNORECASE | re.DOTALL)
#: Any other angle-bracket "tag" from an untrusted field.  A product title has no
#: legitimate reason to contain markup, and leaving ``<script>``/``<system>`` in
#: place gives the model a forged structure to imitate, so all tags are dropped
#: (after the control markers above, which also cover multi-line payloads).
_ANGLE_TAG = re.compile(r"<[^<>]*>", re.DOTALL)
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")


def _sanitize_untrusted(text: str, max_len: int = 120) -> str:
    """Neutralise untrusted text before it reaches the model.

    Product names, tags and scraped titles are attacker-controlled.  We drop
    control characters, fold newlines/tabs into spaces and strip forged control
    markers so a listing can never smuggle role boundaries or multi-line
    "instructions" into the conversation.  The output is length-bounded too.
    """

    if not text:
        return ""
    # Newlines/tabs become spaces *before* the control-character sweep: deleting
    # them outright would glue neighbouring words together.
    cleaned = re.sub(r"[\r\n\t\f\v]+", " ", str(text))
    cleaned = _CONTROL_CHARS.sub("", cleaned)
    cleaned = _FAKE_CONTROL_MARKER.sub("", cleaned)
    cleaned = _ANGLE_TAG.sub("", cleaned)
    cleaned = _WHITESPACE.sub(" ", cleaned).strip()
    return cleaned[:max_len]


def plan_relaxed_search(
    *, query: str, keyword: str | None, category: str | None
) -> tuple[str, str | None] | None:
    """Plan the deterministic Stage-2 relaxed search.

    Returns ``(relaxed_query, relaxed_keyword)`` when a category filter can be
    relaxed, or ``None`` when there is no category to drop.  Price bounds are
    deliberately absent: the caller re-uses the original budget unchanged.
    """

    category_text = (category or "").strip()
    if not category_text:
        return None
    relaxed_query = _merge_query_terms(query, category_text)
    keyword_text = (keyword or "").strip()
    if keyword_text and keyword_text.casefold() == category_text.casefold():
        # A hard keyword that merely repeats the category would re-impose the
        # same over-restrictive filter the relaxation is trying to remove.
        return relaxed_query, None
    return relaxed_query, keyword


def _merge_query_terms(*parts: str | None) -> str:
    """Join distinct terms in order, skipping ones already covered by a peer."""

    merged: list[str] = []
    for raw in parts:
        term = (raw or "").strip()
        if not term:
            continue
        if any(term in existing or existing in term for existing in merged):
            continue
        merged.append(term)
    return " ".join(merged)


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #
async def _search_platform_products(
    ctx: ToolContext,
    query: str,
    *,
    keyword: str | None = None,
    category: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    sort_by: str = "relevance",
) -> str:
    filters = {
        "keyword": keyword,
        "category": category,
        "min_price": min_price,
        "max_price": max_price,
        "sort_by": sort_by,
    }
    # Stage 1: exactly what the model asked for.
    hits, mode = await _platform_search_once(
        ctx,
        query=query,
        keyword=keyword,
        category=category,
        min_price=min_price,
        max_price=max_price,
        sort_by=sort_by,
    )
    relaxed = False
    note: str | None = None
    # Stage 2: a category is a *hint*, not a hard taxonomy.  Untagged listings
    # whose title matches are invisible under a tag-only filter, so on an empty
    # result we retry once without it - never widening the explicit budget red
    # line.  The vector is recomputed *outside* any DB session again.
    if not hits:
        plan = plan_relaxed_search(query=query, keyword=keyword, category=category)
        if plan is not None:
            relaxed = True
            relaxed_query, relaxed_keyword = plan
            hits, mode = await _platform_search_once(
                ctx,
                query=relaxed_query,
                keyword=relaxed_keyword,
                category=None,
                min_price=min_price,
                max_price=max_price,
                sort_by=sort_by,
            )
            if hits:
                note = "未找到精确类目标签，已放宽类目限制按语义与标题召回"
    if not hits:
        return json.dumps(
            {
                "status": "empty",
                "mode": mode,
                "query": query,
                "filters": filters,
                "relaxed": relaxed,
                "results": [],
            },
            ensure_ascii=False,
        )
    results = [
        {
            "id": hit.item.id,
            # Untrusted fields: strip control markers/newlines before the
            # model sees them (indirect prompt-injection defence).
            "name": _sanitize_untrusted(hit.item.name),
            "price": hit.item.price,
            "inventory": hit.item.inventory,
            "tags": [_sanitize_untrusted(tag.name) for tag in hit.item.tags],
            "match_reason": hit.match_reason,
            "score": round(hit.score, 6),
        }
        for hit in hits
    ]
    payload: dict[str, Any] = {
        "status": "ok",
        "mode": mode,
        "filters": filters,
        "relaxed": relaxed,
        "results": results,
    }
    if note is not None:
        payload["note"] = note
    return _truncate(json.dumps(payload, ensure_ascii=False))


async def _platform_search_once(
    ctx: ToolContext,
    *,
    query: str,
    keyword: str | None,
    category: str | None,
    min_price: float | None,
    max_price: float | None,
    sort_by: str,
) -> tuple[list[Any], str]:
    """One retrieval attempt: embed *then* open a short DB session.

    The embedding call is deliberately outside ``database.session()``: holding a
    pooled connection during a 5 s upstream timeout is what let 50 streams
    exhaust the pool.
    """

    query_vector = await items_service.embed_query(ctx.deps.embeddings, query)
    async with ctx.deps.database.session() as session:
        hits, mode = await items_service.search_by_text_hybrid(
            session,
            query,
            embeddings=None,
            vision=None,
            limit=5,
            keyword=keyword,
            category=category,
            min_price=min_price,
            max_price=max_price,
            sort_by=sort_by,
            query_vector=query_vector,
            min_similarity=ctx.deps.settings.EMBEDDING_MIN_SIMILARITY,
        )
    # CLIP cross-modal fallback when text retrieval found nothing: inference
    # happens between two short DB sessions, never inside one.
    if not hits and ctx.deps.vision is not None and getattr(ctx.deps.vision, "available", False):
        try:
            image_vector = await ctx.deps.vision.text_embedding(query)
        except FeatureUnavailableError:
            return hits, mode
        async with ctx.deps.database.session() as session:
            hits = await items_service.search_by_image_vector_hits(session, image_vector, limit=5)
        if hits:
            mode = "python"
    return hits, mode


async def _search_platform_policy(ctx: ToolContext, query: str) -> str:
    # Embed before checking out a connection; the session only runs SQL.
    query_vector = await knowledge_service.embed_query(ctx.deps.embeddings, query)
    async with ctx.deps.database.session() as session:
        hits, mode = await knowledge_service.search_policy_hybrid(
            session,
            query,
            embeddings=None,
            limit=3,
            query_vector=query_vector,
            min_similarity=ctx.deps.settings.POLICY_MIN_SIMILARITY,
        )
        if not hits:
            return json.dumps(
                {"status": "empty", "mode": mode, "query": query, "results": []},
                ensure_ascii=False,
            )
        results = [
            {
                "title": _sanitize_untrusted(hit.item.title),
                "content": (hit.item.content or "")[:260],
                "match_reason": hit.match_reason,
                "score": round(hit.score, 6),
            }
            for hit in hits
        ]
        return _truncate(
            json.dumps({"status": "ok", "mode": mode, "results": results}, ensure_ascii=False)
        )


async def _search_web_price(ctx: ToolContext, item_name: str) -> str:
    try:
        data = await search_market_price(item_name)
    except ScraperUnavailable as exc:
        return f"全网比价不可用：{exc}。请建议用户参考平台内价格。"
    return _truncate(f"全网搜索结果（{item_name}）：{data}")


async def _list_my_orders(ctx: ToolContext) -> str:
    async with ctx.deps.database.session() as session:
        orders = await orders_repository.list_by_buyer(session, ctx.user_id, limit=5)
        if not orders:
            return "该用户还没有订单。"
        lines = [
            f"订单{order.id} | {order.item.name if order.item else '商品已下架'} | "
            f"￥{order.price or 0:.2f} x{order.quantity} | 状态:{order.status} | "
            f"{order.created_at.isoformat() if order.created_at else ''}"
            for order in orders
        ]
        return "最近订单：\n" + "\n".join(lines)


async def _create_order(
    ctx: ToolContext, item_id: int, address: str, quantity: int = 1, item_name: str = ""
) -> str:
    cleaned_address = (address or "").strip()
    if len(cleaned_address) < 5:
        return json.dumps(
            {"status": "need_address", "message": "请先向用户索取省市区街道的详细收货地址"},
            ensure_ascii=False,
        )
    async with ctx.deps.database.session() as session:
        buyer = await session.get(UserModel, ctx.user_id)
        if buyer is None:
            return json.dumps({"status": "error", "message": "用户不存在"}, ensure_ascii=False)
        try:
            result = await orders_service.purchase(
                session,
                item_id=int(item_id),
                buyer=buyer,
                settings=ctx.deps.settings,
                quantity=max(1, int(quantity)),
                address=cleaned_address,
                # Deterministic per tool call: agent retries cannot double-order.
                idempotency_key=f"tool:{ctx.thread_id}:{ctx.tool_call_id}",
                require_approval=True,
                dispatcher=ctx.deps.dispatcher,
            )
        except ApprovalRequiredError:
            raise
        except AppError as exc:
            return json.dumps(
                {
                    "status": "error",
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "status": "success",
                "order_id": result.order.id,
                "item_name": result.item_name or item_name,
                "unit_price": result.unit_price,
                "quantity": result.quantity,
                "remaining_inventory": result.remaining_inventory,
                "message": "下单成功",
            },
            ensure_ascii=False,
        )


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
TOOL_SPECS: dict[str, ToolSpec] = {
    "search_items": ToolSpec(
        name="search_items",
        description=(
            "检索平台真实在售库存（混合检索：语义 + 关键词 + 结构化过滤 + RRF 重排）。"
            "当用户想买某类商品、请求推荐、比价时调用。必须把模糊口语拆成结构化参数："
            "例如“两千左右打CS2的显示器” → query='适合打CS2的显示器'、category='显示器'、"
            "max_price=2000。禁止编造商品和价格。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "用于语义检索的需求描述（保留用途/场景，不要只填类目）",
                },
                "keyword": {"type": "string", "description": "可选的关键词/品牌/型号"},
                "category": {"type": "string", "description": "可选的商品类目，如显示器、手机"},
                "min_price": {"type": "number", "minimum": 0, "description": "最低价（元）"},
                "max_price": {"type": "number", "minimum": 0, "description": "最高价（元）"},
                "sort_by": {
                    "type": "string",
                    "enum": ["relevance", "price_asc", "price_desc", "newest"],
                    "default": "relevance",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_search_platform_products,
    ),
    "search_platform_policy": ToolSpec(
        name="search_platform_policy",
        description=(
            "检索平台规则知识库。用户询问退换货、防骗、运费、纠纷、平台规则时必须调用此工具，"
            "不要用商品检索工具查规则。"
        ),
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "规则类问题"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_search_platform_policy,
    ),
    "search_web_price": ToolSpec(
        name="search_web_price",
        description=(
            "全网比价。仅当用户明确要求查看外部市场价、全网比价、别人卖多少钱时调用；"
            "其他场景严禁调用。"
        ),
        parameters={
            "type": "object",
            "properties": {"item_name": {"type": "string", "description": "要搜索的商品名"}},
            "required": ["item_name"],
            "additionalProperties": False,
        },
        handler=_search_web_price,
    ),
    "list_my_orders": ToolSpec(
        name="list_my_orders",
        description="查询当前用户最近的订单记录。",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        handler=_list_my_orders,
    ),
    "create_order": ToolSpec(
        name="create_order",
        description=(
            "为用户下单。必须在拿到商品 ID 和用户详细收货地址后调用；金额超过人工审核阈值时"
            "系统会挂起等待审批。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "item_id": {"type": "integer", "description": "商品 ID，必须来自库存检索结果"},
                "item_name": {"type": "string", "description": "商品名称"},
                "address": {"type": "string", "description": "详细收货地址"},
                "quantity": {"type": "integer", "minimum": 1, "maximum": 10, "default": 1},
            },
            "required": ["item_id", "address"],
            "additionalProperties": False,
        },
        handler=_create_order,
    ),
}


def openai_tools(names: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """JSON-schema tools, optionally restricted to an intent's allow-list."""

    selected = (
        list(TOOL_SPECS.values())
        if names is None
        else [TOOL_SPECS[name] for name in names if name in TOOL_SPECS]
    )
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in selected
    ]


_JSON_TYPES: dict[str, tuple[type[Any], ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


def validate_tool_arguments(name: str, arguments: Any) -> list[str]:
    """Validate a tool call against its JSON schema (the subset we use).

    LLMs occasionally send strings for numbers or invent extra keys; catching it
    here returns a structured ``INVALID_ARGUMENTS`` observation instead of a
    Python ``TypeError`` deep in a handler, which is also what the reflection
    loop uses to ask the model to fix the call.
    """

    spec = TOOL_SPECS.get(name)
    if spec is None:
        return [f"unknown tool: {name}"]
    if not isinstance(arguments, dict):
        return ["arguments must be a JSON object"]

    issues: list[str] = []
    schema = spec.parameters
    properties = schema.get("properties") or {}
    for required in schema.get("required") or []:
        if required not in arguments:
            issues.append(f"missing required field: {required}")

    if schema.get("additionalProperties") is False:
        for key in arguments:
            if key not in properties:
                issues.append(f"unexpected field: {key}")

    for key, value in arguments.items():
        rule = properties.get(key)
        if not isinstance(rule, dict):
            continue
        expected = rule.get("type")
        if expected in _JSON_TYPES:
            allowed = _JSON_TYPES[expected]
            if isinstance(value, bool) and expected in {"integer", "number"}:
                issues.append(f"{key} must be {expected}")
                continue
            if not isinstance(value, allowed):
                issues.append(f"{key} must be {expected}")
                continue
        if "enum" in rule and value not in rule["enum"]:
            issues.append(f"{key} must be one of {rule['enum']}")
        if isinstance(value, int | float) and not isinstance(value, bool):
            if "minimum" in rule and value < rule["minimum"]:
                issues.append(f"{key} must be >= {rule['minimum']}")
            if "maximum" in rule and value > rule["maximum"]:
                issues.append(f"{key} must be <= {rule['maximum']}")
    return issues


async def execute_tool(name: str, arguments: dict[str, Any], ctx: ToolContext) -> str:
    spec = TOOL_SPECS.get(name)
    if spec is None:
        return json.dumps({"status": "error", "message": f"未知工具: {name}"}, ensure_ascii=False)

    issues = validate_tool_arguments(name, arguments)
    if issues:
        logger.warning("tool %s rejected arguments %s: %s", name, arguments, issues)
        return json.dumps(
            {
                "status": "error",
                "code": "INVALID_ARGUMENTS",
                "message": "工具参数不合法，请修正参数后重试",
                "issues": issues,
                "arguments": arguments,
            },
            ensure_ascii=False,
        )

    try:
        return await spec.handler(ctx, **arguments)
    except ApprovalRequiredError:
        raise
    except FeatureUnavailableError as exc:
        return json.dumps({"status": "unavailable", "message": exc.message}, ensure_ascii=False)
    except TypeError as exc:  # model sent wrong/missing arguments
        logger.warning("tool %s rejected arguments %s: %s", name, arguments, exc)
        return json.dumps({"status": "error", "message": "工具参数不合法"}, ensure_ascii=False)
    except Exception as exc:
        logger.exception("tool %s failed", name)
        return json.dumps(
            {"status": "error", "message": f"工具执行失败: {exc}"}, ensure_ascii=False
        )


def _truncate(text: str) -> str:
    if len(text) <= _MAX_TOOL_CHARS:
        return text
    return text[:_MAX_TOOL_CHARS] + "…(内容已截断)"


__all__ = [
    "TOOL_SPECS",
    "ToolContext",
    "ToolDeps",
    "ToolSpec",
    "execute_tool",
    "openai_tools",
    "validate_tool_arguments",
]
