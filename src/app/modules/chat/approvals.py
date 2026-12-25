"""Human-in-the-loop approvals.

When the agent wants to perform an action above the auto-approval threshold it
does **not** block a worker: it stores a pending approval and tells the user
"submitted for review".  A human then approves or rejects through
``/items/ai/threads/{thread_id}/resume``.

Correctness details that the old code had no answer for:

* the decision is claimed with a conditional ``UPDATE ... WHERE status='pending'``
  so two clicks (or two replicas) cannot both execute the action;
* the resulting purchase is idempotent (its own idempotency key), so even a
  retried ``resume`` cannot double-order;
* approvals expire, and a periodic task closes them, so no workflow stays
  half-suspended forever.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.app.core.config import Settings
from src.app.core.exceptions import (
    AppError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
)
from src.app.core.logging import get_logger, log_extra
from src.app.modules.chat.models import (
    APPROVAL_APPROVED,
    APPROVAL_EXECUTING,
    APPROVAL_EXPIRED,
    APPROVAL_FAILED,
    APPROVAL_PENDING,
    APPROVAL_REJECTED,
    AgentApproval,
)
from src.app.modules.orders import repository as orders_repository
from src.app.modules.orders import service as orders_service
from src.app.modules.users.models import UserModel

logger = get_logger(__name__)

#: Appended to the human's comment when the reconciler has to close a row whose
#: worker died *before* the purchase was committed.  The row is retryable: the
#: user can simply ask again and a brand-new pending approval is created.
RECONCILE_FAILURE_REASON = "审批执行超时中断，请重新发起"

#: ``resolved_order_id`` is set only for the healed branch, so the failure branch
#: must not touch it (a partially written row would otherwise look resolved).


@dataclass(frozen=True)
class ApprovalDecision:
    approval_id: int
    thread_id: str
    status: str
    order_id: int | None = None


def _now() -> datetime:
    return datetime.now(UTC)


def isoformat_utc(value: datetime | None) -> str | None:
    """ISO-8601 with an explicit timezone for every client-facing timestamp.

    PostgreSQL returns aware datetimes, but SQLite (and rows written before the
    timezone was normalised) can return naive values.  Leaving those without an
    offset makes browsers parse them as *local* time, which shifts the approval
    countdown by the UTC offset.
    """

    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _key(
    *,
    user_id: int,
    thread_id: str,
    action: str,
    payload: dict[str, Any],
) -> str:
    """Return a stable, fixed-length storage key for a logical approval identity."""

    payload_json = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    material = json.dumps(
        [user_id, thread_id, action, payload_json],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return f"approval:v2:{digest}"


async def request_approval(
    session: AsyncSession,
    *,
    thread_id: str,
    user_id: int,
    action: str,
    payload: dict[str, Any],
    reason: str,
    settings: Settings,
) -> AgentApproval:
    """Create (or reuse) a **pending** approval for this exact action.

    Only an unexpired row whose status is ``pending`` may be reused.  A decided
    row is history, not a cache entry: returning it would make the runtime emit
    an ``interrupt_required`` card for an approval the user already resolved
    (the "ghost card" bug).  When the deterministic key is already occupied by a
    terminal row we append a random suffix, so a retry after a rejection,
    timeout or execution failure always produces a brand-new pending row.
    """

    key = _key(user_id=user_id, thread_id=thread_id, action=action, payload=payload)
    existing = await _find_active_pending(
        session, thread_id=thread_id, user_id=user_id, action=action, payload=payload
    )
    if existing is not None:
        if _is_expired(existing):
            # A pending row that outlived its TTL must be closed before a new
            # one is created, otherwise two "active" cards exist for one action.
            await _mark_pending_expired(session, existing)
        else:
            return existing

    for attempt in range(3):
        # Attempt 0 uses the deterministic key; retries suffix it so a terminal
        # row with the same key (UNIQUE constraint) does not block the insert.
        idempotency_key = key if attempt == 0 else f"{key}:{uuid.uuid4().hex[:8]}"
        if await _get_by_key(session, idempotency_key) is not None:
            continue

        approval = AgentApproval(
            thread_id=thread_id,
            idempotency_key=idempotency_key,
            user_id=user_id,
            action=action,
            status=APPROVAL_PENDING,
            payload=json.dumps(payload, ensure_ascii=False, default=str),
            reason=reason[:500],
            expires_at=_now() + timedelta(hours=settings.AGENT_APPROVAL_TTL_HOURS),
        )
        session.add(approval)
        try:
            await session.commit()
        except IntegrityError:
            # Another replica created the same approval between our SELECT and
            # INSERT.  Reuse its row when it is still pending, otherwise retry
            # with a suffixed key.
            await session.rollback()
            existing = await _find_active_pending(
                session, thread_id=thread_id, user_id=user_id, action=action, payload=payload
            )
            if existing is not None and not _is_expired(existing):
                return existing
            continue
        except Exception:
            await session.rollback()
            raise
        await session.refresh(approval)
        logger.info(
            "approval requested",
            extra={
                "ctx_approval_id": approval.id,
                "ctx_thread_id": thread_id,
                "ctx_action": action,
            },
        )
        return approval

    raise ConflictError(
        "无法创建审批记录，请稍后重试",
        details={"thread_id": thread_id, "action": action},
    )


async def list_pending(
    session: AsyncSession, thread_id: str | None = None, *, user_id: int | None = None
) -> list[AgentApproval]:
    stmt = select(AgentApproval).where(AgentApproval.status == APPROVAL_PENDING)
    if thread_id:
        stmt = stmt.where(AgentApproval.thread_id == thread_id)
    if user_id is not None:
        stmt = stmt.where(AgentApproval.user_id == user_id)
    stmt = stmt.order_by(AgentApproval.id.desc())
    return list((await session.execute(stmt)).scalars().all())


async def get_for_thread(
    session: AsyncSession, thread_id: str, *, user_id: int | None = None
) -> list[AgentApproval]:
    stmt = select(AgentApproval).where(AgentApproval.thread_id == thread_id)
    if user_id is not None:
        stmt = stmt.where(AgentApproval.user_id == user_id)
    stmt = stmt.order_by(AgentApproval.id.desc())
    return list((await session.execute(stmt)).scalars().all())


async def decide(
    session: AsyncSession,
    *,
    approval_id: int,
    approve: bool,
    actor: UserModel,
    comment: str | None,
    settings: Settings,
    dispatcher: Any | None = None,
) -> ApprovalDecision:
    """Apply a human decision exactly once.

    The approval row and the side effect it authorises are two different
    transactions, so ``approved`` must never be committed *before* the purchase
    succeeds.  For an approval we therefore use a three-step state machine::

        pending --CAS--> executing --purchase--> approved (+ resolved_order_id)
                              \\--failure--> failed (+ reason in decision_comment)

    ``executing`` is the lock: a second click, a retried resume or another
    replica loses the compare-and-set and gets a 409 instead of double-ordering.

    The write-back is a **fencing** CAS, not an unconditional update: the order
    insert and the stock reservation are flushed into this same transaction, and
    if the reconciler closed the row while the purchase was running the CAS
    matches zero rows and the whole transaction is rolled back.  A worker that
    lost the race therefore cannot commit an order the workflow already refused.
    """

    approval = await session.get(AgentApproval, approval_id)
    if approval is None:
        raise NotFoundError("审批记录不存在", details={"approval_id": approval_id})
    if approval.user_id != actor.id and actor.role != "admin":
        raise PermissionDeniedError("无权处理该审批")

    if approval.status != APPROVAL_PENDING:
        raise ConflictError(
            "该审批已被处理",
            details={"approval_id": approval_id, "status": approval.status},
        )
    if _is_expired(approval):
        await _set_status(session, approval, APPROVAL_EXPIRED, actor.id, comment)
        raise ConflictError(
            "该审批已超时，请重新发起",
            details={
                "approval_id": approval_id,
                "status": APPROVAL_EXPIRED,
                "expires_at": isoformat_utc(approval.expires_at),
            },
        )

    if not approve:
        if not await _claim(session, approval_id, APPROVAL_REJECTED, actor.id, comment):
            await session.refresh(approval)
            raise ConflictError(
                "该审批刚刚被其他人处理",
                details={"approval_id": approval_id, "status": approval.status},
            )
        logger.info("approval rejected", extra={"ctx_approval_id": approval_id})
        return ApprovalDecision(approval_id, approval.thread_id, APPROVAL_REJECTED)

    # Elect exactly one executor.  The commit makes the lock visible to other
    # replicas before any business transaction starts.
    if not await _claim(session, approval_id, APPROVAL_EXECUTING, actor.id, comment):
        await session.refresh(approval)
        raise ConflictError(
            "该审批刚刚被其他人处理",
            details={"approval_id": approval_id, "status": approval.status},
        )
    await session.refresh(approval)
    # Copy everything we may need after a rollback expires the ORM instance.
    thread_id = approval.thread_id
    user_id = approval.user_id
    existing_comment = approval.decision_comment
    try:
        payload = json.loads(approval.payload or "{}")
    except (TypeError, ValueError):
        payload = {}

    buyer = await session.get(UserModel, user_id)
    if buyer is None:
        await session.rollback()
        await _record_failure(
            session,
            approval_id,
            existing_comment=existing_comment,
            reason="审批对应的用户不存在",
            actor_id=actor.id,
        )
        raise NotFoundError(
            "审批对应的用户不存在",
            details={"approval_id": approval_id, "status": APPROVAL_FAILED},
        )

    item_id = int(payload.get("item_id", 0))
    quantity = int(payload.get("quantity", 1))
    address = payload.get("address")

    try:
        # ``commit=False``: reservation + order insert stay inside *this*
        # transaction.  If the reconciler has already closed the row (because it
        # observed no order after the stale window), the fencing CAS below finds
        # zero rows and the rollback atomically withdraws both - no double spend.
        result = await orders_service.purchase(
            session,
            item_id=item_id,
            buyer=buyer,
            settings=settings,
            quantity=quantity,
            address=address,
            idempotency_key=f"approval:{approval_id}",
            require_approval=False,  # already approved by a human
            dispatcher=dispatcher,
            commit=False,
        )
    except AppError as exc:
        reason = exc.message
        await session.rollback()
        await _record_failure(
            session,
            approval_id,
            existing_comment=existing_comment,
            reason=reason,
            actor_id=actor.id,
        )
        # Surface the approval id/status to the UI so it can drop the card.
        exc.details["approval_id"] = approval_id
        exc.details["status"] = APPROVAL_FAILED
        raise
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
        await session.rollback()
        await _record_failure(
            session,
            approval_id,
            existing_comment=existing_comment,
            reason=reason,
            actor_id=actor.id,
        )
        raise

    # Fencing CAS: only the executor that still owns ``executing`` may finalise.
    # The reconciler closes orphaned rows with a conditional update of its own,
    # so exactly one of the two writes can win.
    write = await session.execute(
        update(AgentApproval)
        .where(AgentApproval.id == approval_id, AgentApproval.status == APPROVAL_EXECUTING)
        .values(status=APPROVAL_APPROVED, resolved_order_id=result.order.id)
        .execution_options(synchronize_session=False)
    )
    # SQLAlchemy 2.1 no longer types rowcount on Result; DML still returns CursorResult.
    if cast(Any, write).rowcount != 1:
        # The row left ``executing`` while we were executing (the reconciler won
        # the race).  Discard the flushed order and the stock decrement together:
        # committing them would be an order nobody is allowed to accept.
        await session.rollback()
        logger.warning(
            "approval fencing rejected the write-back; transaction rolled back",
            extra=log_extra(
                event="approval_fencing_rejected",
                approval_id=approval_id,
                thread_id=thread_id,
                order_id=result.order.id,
            ),
        )
        raise ConflictError(
            "审批执行超时已终止，请重新发起",
            details={"approval_id": approval_id, "status": APPROVAL_FAILED},
        )

    await session.commit()
    # Only now is the order durable; a notification for a rolled-back purchase
    # would be a false alert to the seller.
    await orders_service.notify_order_placed(
        dispatcher,
        item_id=item_id,
        buyer_id=user_id,
        address=address,
        quantity=quantity,
    )
    logger.info(
        "approval approved and executed",
        extra={"ctx_approval_id": approval_id, "ctx_order_id": result.order.id},
    )
    return ApprovalDecision(approval_id, thread_id, APPROVAL_APPROVED, result.order.id)


async def expire_stale(session: AsyncSession, *, now: datetime | None = None) -> int:
    """Close abandoned approvals.

    Only ``pending`` rows are touched: ``executing`` is owned by a live worker
    (and may still commit), while ``approved``/``rejected``/``failed`` are
    already terminal.  A blanket update would race the decision path.
    """

    moment = now or _now()
    result = await session.execute(
        update(AgentApproval)
        .where(AgentApproval.status == APPROVAL_PENDING, AgentApproval.expires_at <= moment)
        .values(status=APPROVAL_EXPIRED, decided_at=moment)
        .execution_options(synchronize_session=False)
    )
    await session.commit()
    # SQLAlchemy 2.1 no longer types rowcount on Result; DML still returns CursorResult.
    count = int(cast(Any, result).rowcount or 0)
    if count:
        logger.info("expired stale approvals", extra={"ctx_count": count})
    return count


async def reconcile_stuck_executing(
    session: AsyncSession,
    *,
    stale_after_seconds: int = 120,
    now: datetime | None = None,
) -> dict[str, int]:
    """Recover approvals orphaned in ``executing`` by a crashed worker.

    ``executing`` is the lock that elects a single executor, but the executor and
    the business transaction are different units of work: the process can die
    after ``orders_service.purchase()`` committed the order and before the
    ``approved`` write-back.  Blindly marking such a row ``failed`` would lose a
    paid order and let the user buy the same item twice, so the reconciler asks
    the database what actually happened:

    * an order with ``idempotency_key == "approval:{id}"`` exists -> the side
      effect succeeded; heal the row to ``approved`` with its ``resolved_order_id``;
    * no such order -> nothing was committed; close it as ``failed`` (retryable).

    Both branches are conditional updates (``WHERE status='executing'``), so a
    worker that recovers concurrently, or a second reconciler replica, can never
    overwrite a state that already moved on.  The comparison is done twice: the
    SQL pre-filter is cheap on PostgreSQL, and ``_is_older_than`` re-checks in
    Python because SQLite stores naive datetimes whose string ordering must not
    be trusted for the "still active" decision.
    """

    moment = _as_utc(now) if now is not None else _now()
    window = max(1, int(stale_after_seconds))
    cutoff = moment - timedelta(seconds=window)

    stmt = (
        select(AgentApproval)
        .where(
            AgentApproval.status == APPROVAL_EXECUTING,
            # ``decided_at IS NULL`` cannot be judged by SQL, but an executing row
            # written by a crashed/legacy worker must not live forever: it is
            # re-checked below against created_at.
            or_(AgentApproval.decided_at.is_(None), AgentApproval.decided_at <= cutoff),
        )
        .order_by(AgentApproval.id)
    )
    rows = list((await session.execute(stmt)).scalars().all())

    healed = 0
    failed = 0
    for row in rows:
        if not _is_older_than(_executing_started_at(row), cutoff):
            continue  # still inside the grace window: a live worker owns it

        order = await orders_repository.get_by_idempotency_key(session, f"approval:{row.id}")
        if order is not None:
            applied = await _cas_executing(
                session,
                row.id,
                {
                    "status": APPROVAL_APPROVED,
                    "resolved_order_id": order.id,
                    "decided_at": moment,
                },
            )
            if applied:
                healed += 1
                logger.warning(
                    "reconciled an executing approval that had already placed its order",
                    extra=log_extra(
                        event="approval_reconciled_approved",
                        approval_id=row.id,
                        order_id=order.id,
                        thread_id=row.thread_id,
                    ),
                )
            continue

        applied = await _cas_executing(
            session,
            row.id,
            {
                "status": APPROVAL_FAILED,
                "decision_comment": _merge_comment(row.decision_comment, RECONCILE_FAILURE_REASON),
                "decided_at": moment,
            },
        )
        if applied:
            failed += 1
            logger.warning(
                "reconciled an executing approval whose order was never committed",
                extra=log_extra(
                    event="approval_reconciled_failed",
                    approval_id=row.id,
                    thread_id=row.thread_id,
                    stale_after_seconds=window,
                ),
            )

    return {"healed": healed, "failed": failed}


def serialize(approval: AgentApproval) -> dict[str, Any]:
    try:
        payload = json.loads(approval.payload or "{}")
    except json.JSONDecodeError:
        payload = {}
    return {
        "approval_id": approval.id,
        "thread_id": approval.thread_id,
        "action": approval.action,
        "status": approval.status,
        "payload": payload,
        "reason": approval.reason,
        "decision_comment": approval.decision_comment,
        "resolved_order_id": approval.resolved_order_id,
        "created_at": isoformat_utc(approval.created_at),
        "expires_at": isoformat_utc(approval.expires_at),
    }


async def _get_by_key(session: AsyncSession, key: str) -> AgentApproval | None:
    stmt = select(AgentApproval).where(AgentApproval.idempotency_key == key)
    return (await session.execute(stmt)).scalars().first()


async def _find_active_pending(
    session: AsyncSession,
    *,
    thread_id: str,
    user_id: int,
    action: str,
    payload: dict[str, Any],
) -> AgentApproval | None:
    """Newest ``pending`` row for this action whose payload matches exactly."""

    stmt = (
        select(AgentApproval)
        .where(
            AgentApproval.thread_id == thread_id,
            AgentApproval.user_id == user_id,
            AgentApproval.action == action,
            AgentApproval.status == APPROVAL_PENDING,
        )
        .order_by(AgentApproval.id.desc())
    )
    for row in (await session.execute(stmt)).scalars():
        if _same_payload(row.payload, payload):
            return row
    return None


def _same_payload(blob: str | None, payload: dict[str, Any]) -> bool:
    """Compare parsed JSON, not raw text: key order/whitespace are irrelevant."""

    try:
        stored = json.loads(blob or "{}")
    except (TypeError, ValueError):
        return False
    return isinstance(stored, dict) and stored == payload


async def _mark_pending_expired(session: AsyncSession, approval: AgentApproval) -> None:
    """Expire a still-pending row before it is replaced by a fresh one."""

    result = await session.execute(
        update(AgentApproval)
        .where(AgentApproval.id == approval.id, AgentApproval.status == APPROVAL_PENDING)
        .values(status=APPROVAL_EXPIRED, decided_at=_now())
        .execution_options(synchronize_session=False)
    )
    await session.commit()
    if cast(Any, result).rowcount != 1:
        logger.info(
            "pending approval changed before it could be expired",
            extra={"ctx_approval_id": approval.id},
        )


async def _record_failure(
    session: AsyncSession,
    approval_id: int,
    *,
    existing_comment: str | None,
    reason: str,
    actor_id: int,
) -> None:
    """Persist the terminal ``failed`` state after the caller rolled back."""

    await session.execute(
        update(AgentApproval)
        .where(AgentApproval.id == approval_id, AgentApproval.status == APPROVAL_EXECUTING)
        .values(
            status=APPROVAL_FAILED,
            decision_comment=_merge_comment(existing_comment, reason),
            decision_by=actor_id,
            decided_at=_now(),
        )
        .execution_options(synchronize_session=False)
    )
    await session.commit()


def _merge_comment(existing: str | None, reason: str) -> str:
    """Append the failure reason to the human's comment, capped at the column size."""

    previous = (existing or "").strip()
    failure = (reason or "").strip()
    merged = f"{previous}；{failure}" if previous and failure else failure or previous
    return merged[:512]


async def _claim(
    session: AsyncSession, approval_id: int, status: str, actor_id: int, comment: str | None
) -> bool:
    """Compare-and-set ``pending -> status``; exactly one caller wins.

    ``decided_at`` is stamped here on **every** transition, so for
    ``APPROVAL_EXECUTING`` it doubles as "the moment this worker started
    executing".  The reconciler relies on that timestamp to tell a live executor
    apart from one whose process died; it is always an aware UTC value (or a
    UTC-interpreted naive value after a SQLite round-trip).
    """

    result = await session.execute(
        update(AgentApproval)
        .where(AgentApproval.id == approval_id, AgentApproval.status == APPROVAL_PENDING)
        .values(status=status, decided_at=_now(), decision_by=actor_id, decision_comment=comment)
        .execution_options(synchronize_session=False)
    )
    await session.commit()
    return bool(cast(Any, result).rowcount == 1)


async def _cas_executing(session: AsyncSession, approval_id: int, values: dict[str, Any]) -> bool:
    """Conditional update scoped to rows that are *still* executing.

    Returns False when a live worker (or a concurrent reconciler) won the race;
    the caller must not count that row as reconciled.
    """

    result = await session.execute(
        update(AgentApproval)
        .where(AgentApproval.id == approval_id, AgentApproval.status == APPROVAL_EXECUTING)
        .values(**values)
        .execution_options(synchronize_session=False)
    )
    await session.commit()
    return bool(cast(Any, result).rowcount == 1)


async def _set_status(
    session: AsyncSession, approval: AgentApproval, status: str, actor_id: int, comment: str | None
) -> None:
    approval.status = status
    approval.decided_at = _now()
    approval.decision_by = actor_id
    approval.decision_comment = comment
    await session.commit()


def _is_expired(approval: AgentApproval) -> bool:
    if approval.expires_at is None:
        return False
    expires = approval.expires_at
    if expires.tzinfo is None:  # SQLite returns naive datetimes
        expires = expires.replace(tzinfo=UTC)
    return expires <= _now()


def _as_utc(value: datetime) -> datetime:
    """Normalise to aware UTC (SQLite hands back naive values)."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _executing_started_at(row: AgentApproval) -> datetime | None:
    """Start timestamp of an ``executing`` row, with a legacy fallback.

    ``_claim`` always stamps ``decided_at``; ``created_at`` only matters for a
    row forced into ``executing`` by an old build or a manual repair, which must
    still be reclaimable instead of living forever.
    """

    return row.decided_at or row.created_at


def _is_older_than(value: datetime | None, cutoff: datetime) -> bool:
    """Timezone-safe ``value <= cutoff``.

    The SQL pre-filter runs with the database dialect's own datetime handling;
    this second check makes the destructive decision independent of whether the
    stored value came back naive (SQLite) or aware (PostgreSQL).
    """

    if value is None:
        return True
    return _as_utc(value) <= cutoff


__all__ = [
    "RECONCILE_FAILURE_REASON",
    "ApprovalDecision",
    "decide",
    "expire_stale",
    "get_for_thread",
    "isoformat_utc",
    "list_pending",
    "reconcile_stuck_executing",
    "request_approval",
    "serialize",
]
