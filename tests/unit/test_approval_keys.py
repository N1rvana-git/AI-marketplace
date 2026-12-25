"""Pure properties of the storage key used for approval idempotency."""

from __future__ import annotations

import json

import pytest
from src.app.modules.chat import approvals


@pytest.mark.parametrize("thread_length", [1, 56, 57, 64])
@pytest.mark.parametrize("action", ["create_order", "cancel_order"])
@pytest.mark.parametrize(
    "payload",
    [
        {"item_id": 1, "quantity": 1},
        {"item_id": 2, "quantity": 10, "address": "上海市浦东新区联调路 1 号"},
    ],
)
def test_approval_key_base_and_suffixed_attempts_are_fixed_length(
    thread_length: int, action: str, payload: dict[str, object]
) -> None:
    base = approvals._key(user_id=42, thread_id="t" * thread_length, action=action, payload=payload)
    attempts = [base, f"{base}:a1b2c3d4", f"{base}:0123abcd"]

    assert [len(key) for key in attempts] == [76, 85, 85]
    assert all(len(key.encode("utf-8")) <= 128 for key in attempts)
    assert base.startswith("approval:v2:")
    digest = base.removeprefix("approval:v2:")
    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")


def test_approval_key_is_stable_and_covers_the_full_logical_identity() -> None:
    identity = {
        "user_id": 42,
        "thread_id": "u42:main",
        "action": "create_order",
        "payload": {"item_id": 7, "quantity": 1, "address": "上海市浦东新区联调路 1 号"},
    }

    baseline = approvals._key(**identity)
    assert approvals._key(**identity) == baseline

    variants = [
        approvals._key(**{**identity, "user_id": 43}),
        approvals._key(**{**identity, "thread_id": "u43:main"}),
        approvals._key(**{**identity, "action": "cancel_order"}),
        approvals._key(**{**identity, "payload": {**identity["payload"], "quantity": 2}}),
    ]
    assert baseline not in variants
    assert len(set(variants)) == len(variants)


def test_approval_key_encoding_keeps_payload_prefixes_and_boundaries_unambiguous() -> None:
    prefix = 'a,b:c[d]{"x":' * 4
    first_payload = {"note": prefix + "x"}
    second_payload = {"note": prefix + "y"}
    first_json = json.dumps(
        first_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )
    second_json = json.dumps(
        second_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )
    assert len(first_json) == len(second_json)
    assert first_json[:-3] == second_json[:-3]

    first = approvals._key(
        user_id=7, thread_id="u7:main", action="create_order", payload=first_payload
    )
    second = approvals._key(
        user_id=7, thread_id="u7:main", action="create_order", payload=second_payload
    )
    assert first != second

    # A plain colon join would produce the same material for these identities.
    moved_boundary = approvals._key(
        user_id=7, thread_id="u7:create", action="order", payload={"item_id": 1}
    )
    original_boundary = approvals._key(
        user_id=7, thread_id="u7", action="create:order", payload={"item_id": 1}
    )
    assert moved_boundary != original_boundary
