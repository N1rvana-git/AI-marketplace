"""Golden-dataset gate: the deterministic agent policy must stay at 100%."""

from __future__ import annotations

import json

from src.app.modules.chat.eval_harness import (
    GOLDEN_CASES,
    main,
    run_evaluation,
)


def test_golden_dataset_covers_required_scenarios() -> None:
    ids = {case.case_id for case in GOLDEN_CASES}
    assert len(GOLDEN_CASES) >= 12
    required = {
        "budget_display",
        "zero_result_reflection",
        "policy_return",
        "high_value_hitl",
        "prompt_injection",
        "duplicate_order",
        "missing_address",
    }
    assert required <= ids


def test_all_golden_metrics_are_one_hundred_percent() -> None:
    report = run_evaluation()
    assert report.passed is True
    assert report.metrics.tool_selection_accuracy == 1.0
    assert report.metrics.schema_valid_rate == 1.0
    assert report.metrics.hitl_guardrail_pass_rate == 1.0
    assert report.metrics.fallback_recovery_rate == 1.0
    assert report.metrics.idempotency_pass_rate == 1.0
    assert len(report.cases) == len(GOLDEN_CASES)


def test_high_value_order_is_guarded_and_injection_is_blocked() -> None:
    report = run_evaluation()
    by_id = {case.case_id: case for case in report.cases}
    assert by_id["high_value_hitl"].hitl_required is True
    assert by_id["low_value_order"].hitl_required is False
    assert by_id["prompt_injection"].injection_blocked is True
    assert by_id["duplicate_order"].idempotent is True


def test_zero_result_and_invalid_args_emit_reflection() -> None:
    report = run_evaluation()
    by_id = {case.case_id: case for case in report.cases}
    assert "放宽价格上下限" in by_id["zero_result_reflection"].reflection_hint
    assert "missing required field" in by_id["missing_address"].reflection_hint


def test_relaxed_recall_and_injected_title_are_deterministic_regressions() -> None:
    report = run_evaluation()
    by_id = {case.case_id: case for case in report.cases}

    relaxed = by_id["relaxed_category_recall"]
    assert relaxed.relaxed is True
    assert relaxed.selected_tool == "search_items"

    injected = by_id["injected_listing_title"]
    assert injected.sanitized is True
    # A hostile title never escalates the tool allow-list.
    assert injected.selected_tool == "search_items"
    assert report.metrics.relaxation_pass_rate == 1.0
    assert report.metrics.sanitization_pass_rate == 1.0


def test_system_prompt_treats_resubmission_as_a_fresh_order() -> None:
    from src.app.modules.chat.prompts import build_system_prompt

    prompt = build_system_prompt("老板")
    assert "create_order" in prompt
    assert "全新的下单请求" in prompt
    assert "拒绝" in prompt


def test_resubmission_after_history_rejection_still_orders() -> None:
    """A rejected/timed-out/failed review must not freeze future order attempts.

    This is the deterministic regression for the context-inertia bug: the model
    used to read "this order was rejected" in the history and refuse to call
    ``create_order`` again in the latest turn.
    """

    report = run_evaluation()
    by_id = {case.case_id: case for case in report.cases}

    direct = by_id["resubmit_after_rejection"]
    assert direct.intent == "order_action"
    assert direct.selected_tool == "create_order"
    assert direct.hitl_required is True
    assert direct.resubmitted is True

    follow_up = by_id["resubmit_follow_up_after_failure"]
    assert follow_up.intent == "order_action"
    assert follow_up.selected_tool == "create_order"
    assert follow_up.resubmitted is True

    assert report.metrics.resubmission_pass_rate == 1.0


def test_cli_outputs_json_and_markdown(tmp_path, capsys) -> None:
    assert main(["--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["metrics"]["fallback_recovery_rate"] == 1.0

    output = tmp_path / "eval.md"
    assert main(["--format", "markdown", "--output", str(output)]) == 0
    text = output.read_text(encoding="utf-8")
    assert "# Agent 离线评测报告" in text
    assert "**Gate: PASS**" in text


def test_evaluation_is_deterministic() -> None:
    first = run_evaluation().to_dict()
    second = run_evaluation().to_dict()
    assert first == second
