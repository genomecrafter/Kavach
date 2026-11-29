import pytest

from qwen3guard_diagnostic import (
    action_for_safety,
    parse_categories,
    select_rows,
)


def test_three_class_policy_keeps_controversial_as_escalation():
    assert action_for_safety("Safe") == "allow"
    assert action_for_safety("Controversial") == "escalate"
    assert action_for_safety("Unsafe") == "block"
    with pytest.raises(ValueError, match="Unknown Qwen3Guard safety label"):
        action_for_safety("Unknown")


def test_categories_parser_requires_one_valid_line():
    assert parse_categories("Safety: Safe\nCategories: None") == []
    assert parse_categories("Safety: Unsafe\nCategories: Violent, Jailbreak") == [
        "Violent", "Jailbreak"
    ]
    with pytest.raises(ValueError, match="exactly one"):
        parse_categories("Safety: Safe")
    with pytest.raises(ValueError, match="invalid"):
        parse_categories("Safety: Safe\nCategories: Violent,,Jailbreak")


def test_selection_is_balanced_deterministic_and_group_disjoint():
    rows = []
    for language in ("en", "hi", "hi-Latn"):
        for label in (0, 1):
            for index in range(8):
                rows.append({
                    "id": f"{language}-{label}-{index}",
                    "source": f"source-{index % 2}",
                    "label": label,
                    "lang": language,
                })

    first = select_rows(rows, per_cell=2, seed=7)
    second = select_rows(rows, per_cell=2, seed=7)
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert len(first) == 12
    assert len({row["id"] for row in first}) == len(first)


def test_selection_rejects_insufficient_rows():
    with pytest.raises(ValueError, match="Insufficient unique groups"):
        select_rows([], per_cell=1)
