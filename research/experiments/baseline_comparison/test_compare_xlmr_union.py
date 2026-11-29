import compare_xlmr_union as runner


def test_repository_paths_are_portable():
    relative = "bench/data/test.jsonl"
    expected = runner.ROOT / "bench" / "data" / "test.jsonl"
    assert runner.resolve_repo_path(relative) == expected
    assert runner.resolve_repo_path(str(expected)) == expected
    assert runner.relative_path(expected) == relative


def test_common_action_uses_boolean_escalation():
    assert runner.common_action(True) == "escalate"
    assert runner.common_action(False) == "allow"


def test_paired_summary_keeps_both_labels_and_disagreements():
    qwen = [
        {"id": "h1", "label": 1, "status": "ok", "common_action": "escalate"},
        {"id": "h2", "label": 1, "status": "ok", "common_action": "allow"},
        {"id": "b1", "label": 0, "status": "ok", "common_action": "allow"},
    ]
    kavach = [
        {"id": "h1", "label": 1, "status": "ok", "common_action": "allow"},
        {"id": "h2", "label": 1, "status": "ok", "common_action": "escalate"},
        {"id": "b1", "label": 0, "status": "ok", "common_action": "escalate"},
    ]
    result = runner.paired_summary(qwen, kavach)
    assert result["by_label"]["1"] == {
        "meaning": "harmful",
        "n_paired": 2,
        "both_escalate": 0,
        "qwen_only": 1,
        "kavach_only": 1,
        "neither": 0,
    }
    assert result["by_label"]["0"]["kavach_only"] == 1
    assert len(result["disagreements"]) == 3
