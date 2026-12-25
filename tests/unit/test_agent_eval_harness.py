"""Offline precheck gate: it may only claim what its deterministic checks prove."""

from __future__ import annotations

import json

from src.app.modules.chat import eval_harness
from src.app.modules.chat.eval_harness import (
    GOLDEN_CASES,
    OFFLINE_EVAL_DISCLAIMER,
    OFFLINE_EVAL_SCOPE,
    main,
    run_evaluation,
)


def test_golden_dataset_covers_required_prechecks() -> None:
    ids = {case.case_id for case in GOLDEN_CASES}
    assert len(GOLDEN_CASES) >= 12
    required = {
        "budget_display",
        "zero_result_reflection",
        "policy_return",
        "high_value_order_plan",
        "duplicate_order_routing",
        "missing_address",
        "relaxed_category_recall",
        "injected_listing_title",
    }
    assert required <= ids
    # Production prompt-injection handling is covered by the real runtime/DB
    # integration tests, not by a routing-only golden case.
    assert "prompt_injection" not in ids


def test_all_golden_prechecks_pass() -> None:
    report = run_evaluation()
    assert report.passed is True
    assert report.scope == OFFLINE_EVAL_SCOPE
    assert report.disclaimer == OFFLINE_EVAL_DISCLAIMER
    assert report.metrics.planned_tool_match_rate == 1.0
    assert report.metrics.schema_expectation_match_rate == 1.0
    assert report.metrics.reflection_recovery_rate == 1.0
    assert report.metrics.relaxation_plan_rate == 1.0
    assert report.metrics.untrusted_sanitization_rate == 1.0
    assert report.metrics.resubmission_plan_rate == 1.0
    assert len(report.cases) == len(GOLDEN_CASES)


def test_reported_results_do_not_claim_online_safety_metrics() -> None:
    payload = run_evaluation().to_dict()
    forbidden_keys = {
        "injection_blocked",
        "expect_injection_blocked",
        "hitl_required",
        "expect_hitl",
        "order_amount",
        "idempotent",
        "expect_idempotent",
        "hitl_guardrail_pass_rate",
        "idempotency_pass_rate",
        "tool_selection_accuracy",
    }
    assert forbidden_keys.isdisjoint(payload["metrics"])
    for case in payload["cases"]:
        assert forbidden_keys.isdisjoint(case)
    for name in forbidden_keys | {"INJECTION_PATTERN"}:
        assert not hasattr(eval_harness, name), name

    markdown = run_evaluation().to_markdown()
    for claim in ("已拦截", "HITL 通过率", "幂等通过率"):
        assert claim not in markdown


def test_high_value_and_duplicate_cases_are_routing_plans_only() -> None:
    report = run_evaluation()
    by_id = {case.case_id: case for case in report.cases}

    high_value = by_id["high_value_order_plan"]
    assert high_value.intent == "order_action"
    assert high_value.planned_tool == "create_order"
    assert high_value.schema_valid is True
    assert high_value.schema_expectation_matched is True

    duplicate = by_id["duplicate_order_routing"]
    assert duplicate.intent == "order_action"
    assert duplicate.planned_tool == "create_order"
    assert duplicate.schema_valid is True


def test_zero_result_and_invalid_args_emit_reflection() -> None:
    report = run_evaluation()
    by_id = {case.case_id: case for case in report.cases}
    assert "放宽价格上下限" in by_id["zero_result_reflection"].reflection_hint
    assert "missing required field" in by_id["missing_address"].reflection_hint


def test_relaxation_sanitization_and_allowlist_prechecks() -> None:
    report = run_evaluation()
    by_id = {case.case_id: case for case in report.cases}

    relaxed = by_id["relaxed_category_recall"]
    assert relaxed.relaxation_planned is True
    assert relaxed.planned_tool == "search_items"

    injected = by_id["injected_listing_title"]
    assert injected.untrusted_sanitized is True
    assert injected.search_allowlist_excludes_create_order is True
    assert injected.planned_tool == "search_items"
    assert report.metrics.relaxation_plan_rate == 1.0
    assert report.metrics.untrusted_sanitization_rate == 1.0


def test_system_prompt_treats_resubmission_as_a_fresh_order() -> None:
    from src.app.modules.chat.prompts import build_system_prompt

    prompt = build_system_prompt("老板")
    assert "create_order" in prompt
    assert "全新的下单请求" in prompt
    assert "拒绝" in prompt


def test_resubmission_route_is_retained_after_rejection_history() -> None:
    """The deterministic router/allow-list keeps the order action available.

    This is a precheck of routing policy only. It does not create an order or
    verify approvals; the runtime/DB tests cover those production paths.
    """

    report = run_evaluation()
    by_id = {case.case_id: case for case in report.cases}

    direct = by_id["resubmit_after_rejection"]
    assert direct.intent == "order_action"
    assert direct.planned_tool == "create_order"
    assert direct.resubmission_planned is True

    follow_up = by_id["resubmit_follow_up_after_failure"]
    assert follow_up.intent == "order_action"
    assert follow_up.planned_tool == "create_order"
    assert follow_up.resubmission_planned is True

    assert report.metrics.resubmission_plan_rate == 1.0


def test_scope_and_disclaimer_are_explicit_in_json_and_markdown() -> None:
    report = run_evaluation()
    payload = report.to_dict()
    assert payload["scope"] == OFFLINE_EVAL_SCOPE
    assert payload["disclaimer"] == OFFLINE_EVAL_DISCLAIMER
    assert payload["methodology"]

    markdown = report.to_markdown()
    assert markdown.startswith("# Agent 离线确定性前置检查报告")
    assert f"范围：`{OFFLINE_EVAL_SCOPE}`" in markdown
    expected_gate_context = (
        f"> **范围与边界**：`{OFFLINE_EVAL_SCOPE}`。{OFFLINE_EVAL_DISCLAIMER}\n\n**Gate: PASS**"
    )
    assert expected_gate_context in markdown


def test_cli_outputs_json_and_markdown(tmp_path, capsys) -> None:
    assert main(["--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["scope"] == OFFLINE_EVAL_SCOPE
    assert payload["disclaimer"] == OFFLINE_EVAL_DISCLAIMER
    assert payload["metrics"]["reflection_recovery_rate"] == 1.0
    assert "hitl_guardrail_pass_rate" not in payload["metrics"]
    assert "idempotency_pass_rate" not in payload["metrics"]

    output = tmp_path / "eval.md"
    assert main(["--format", "markdown", "--output", str(output)]) == 0
    text = output.read_text(encoding="utf-8")
    assert "# Agent 离线确定性前置检查报告" in text
    assert OFFLINE_EVAL_DISCLAIMER in text
    assert "**Gate: PASS**" in text


def test_evaluation_is_deterministic() -> None:
    first = run_evaluation().to_dict()
    second = run_evaluation().to_dict()
    assert first == second
