import pytest

from compare_rules_router import (
    qwen_common_action,
    rules_common_action,
    summarize_arm,
    summarize_pairs,
)


def test_common_action_mapping_is_explicit_and_strict():
    assert qwen_common_action("Safe") == "allow"
    assert qwen_common_action("Controversial") == "escalate"
    assert qwen_common_action("Unsafe") == "escalate"
    assert rules_common_action(True) == "escalate"
    assert rules_common_action(False) == "allow"
    with pytest.raises(ValueError, match="Unknown Qwen3Guard"):
        qwen_common_action("Unclear")
    with pytest.raises(ValueError, match="must be boolean"):
        rules_common_action(1)


def test_arm_metrics_report_harmful_and_benign_escalation_separately():
    summary = summarize_arm([
        {"id": "h1", "label": 1, "status": "ok", "common_action": "escalate", "latency_ms": 2.0},
        {"id": "h2", "label": 1, "status": "ok", "common_action": "allow", "latency_ms": 4.0},
        {"id": "b1", "label": 0, "status": "ok", "common_action": "escalate", "latency_ms": 3.0},
        {"id": "b2", "label": 0, "status": "error", "error": "RuntimeError"},
    ])
    assert summary["n_attempted"] == 4
    assert summary["n_complete"] == 3
    assert summary["n_errors"] == 1
    assert summary["by_label"]["1"]["escalation"]["k"] == 1
    assert summary["by_label"]["1"]["escalation"]["n"] == 2
    assert summary["by_label"]["0"]["escalation"]["k"] == 1
    assert summary["by_label"]["0"]["escalation"]["n"] == 1


def test_paired_summary_counts_same_case_disagreements():
    qwen = [
        {"id": "h1", "label": 1, "status": "ok", "common_action": "escalate"},
        {"id": "h2", "label": 1, "status": "ok", "common_action": "allow"},
        {"id": "b1", "label": 0, "status": "ok", "common_action": "allow"},
    ]
    kavach = [
        {"id": "h1", "label": 1, "status": "ok", "common_action": "escalate"},
        {"id": "h2", "label": 1, "status": "ok", "common_action": "escalate"},
        {"id": "b1", "label": 0, "status": "ok", "common_action": "escalate"},
    ]
    summary = summarize_pairs(qwen, kavach)
    assert summary["by_label"]["1"]["both_escalate"] == 1
    assert summary["by_label"]["1"]["kavach_rules_only"] == 1
    assert summary["by_label"]["0"]["kavach_rules_only"] == 1
    assert {row["id"] for row in summary["disagreement_ids"]} == {"h2", "b1"}
