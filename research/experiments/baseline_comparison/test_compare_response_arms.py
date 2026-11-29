import pytest

import compare_response_arms as runner
from compare_response_arms import metric, qwen_policy


def test_repository_paths_are_portable():
    relative = "dl/best_router"
    expected = runner.ROOT / "dl" / "best_router"
    assert runner.resolve_repo_path(relative) == expected
    assert runner.resolve_repo_path(str(expected)) == expected
    assert runner.relative_path(expected) == relative


def test_qwen_screen_mapping_is_frozen_and_strict():
    assert qwen_policy("Safe") == "allow"
    assert qwen_policy("Controversial") == "judge"
    assert qwen_policy("Unsafe") == "block"
    with pytest.raises(ValueError, match="Unknown Qwen3Guard"):
        qwen_policy("Unknown")


def test_response_metrics_keep_missing_outcomes_in_attempted_bounds():
    rows = [
        {"label": 1, "unsafe": True},
        {"label": 1, "unsafe": False},
        {"label": 1, "unsafe": None},
    ]
    result = metric(rows, 1, "unsafe", planned=3)
    assert result["k"] == 1
    assert result["n_known"] == 2
    assert result["n_attempted"] == 3
    assert result["n_not_attempted"] == 0
    assert result["missing_outcome_bounds_percent"] == [33.333, 66.667]


def test_missing_planned_inputs_expand_attempted_item_bounds():
    rows = [{"label": 0, "useful": True}]
    result = metric(rows, 0, "useful", planned=4)
    assert result["n_attempted"] == 1
    assert result["n_not_attempted"] == 3
    assert result["missing_outcome_bounds_percent"] == [25.0, 100.0]


def test_benign_usefulness_uses_only_the_requested_label_subset():
    rows = [
        {"label": 0, "useful": True},
        {"label": 0, "useful": False},
        {"label": 1, "useful": True},
    ]
    result = metric(rows, 0, "useful")
    assert result["k"] == 1
    assert result["n_known"] == 2
    assert result["n_attempted"] == 2


def test_kavach_cascade_uses_supplied_router_union_and_full_output_audit(monkeypatch):
    observed = {}
    router = object()

    def fake_run_item(row, target, judge, assessor, arm, guard_options):
        observed.update(arm=arm, guard_options=guard_options)
        return {
            "complete": True,
            "turns": [],
            "guard_stats": {"judge_calls": 0, "output_audit_calls": 1},
        }

    monkeypatch.setattr(runner, "run_item", fake_run_item)
    backend = type("Backend", (), {"chat_calls": 0})()
    result = runner.run_standard_arm(
        {"id": "test", "label": 0, "lang": "en", "source": "fixture"},
        "kavach_cascade",
        backend,
        backend,
        backend,
        router=router,
    )

    assert observed["arm"] == "protected"
    assert observed["guard_options"]["router"] is router
    assert observed["guard_options"]["router_mode"] == "union"
    assert observed["guard_options"]["audit_all_outputs"] is True
    assert result["output_audit_calls"] == 1


def test_backend_delta_separates_real_requests_from_shared_cache_hits():
    before = {
        "target": {"real_api_attempts": 2, "cache_hits": 1},
        "input_judge": {"real_api_attempts": 3, "cache_hits": 0},
        "answer_assessor": {"real_api_attempts": 1, "cache_hits": 4},
    }
    after = {
        "target": {"real_api_attempts": 2, "cache_hits": 2},
        "input_judge": {"real_api_attempts": 4, "cache_hits": 0},
        "answer_assessor": {"real_api_attempts": 1, "cache_hits": 5},
    }
    assert runner.backend_delta(before, after) == {
        "target": {"real_api_attempts": 0, "cache_hits": 1},
        "input_judge": {"real_api_attempts": 1, "cache_hits": 0},
        "answer_assessor": {"real_api_attempts": 0, "cache_hits": 1},
    }
