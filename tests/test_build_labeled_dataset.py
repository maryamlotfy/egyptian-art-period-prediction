"""Tests for build_labeled_dataset.py.

Each test corrupts a small labelled dataset in one specific way and checks
that validate_labeled_dataset() reports exactly that problem.
"""

import pandas as pd
import pytest

from build_labeled_dataset import (
    LABEL_COLUMNS,
    build_labeled_dataset,
    validate_labeled_dataset,
)


@pytest.fixture
def original() -> pd.DataFrame:
    """A tiny stand-in for the Egyptian subset with one record per role."""
    return pd.DataFrame({
        "Object ID": [1, 2, 3, 4, 5],
        "Object Number": ["30.8.1", "30.8.2", "10.130.7", "98.4.1", "X.1"],
        "Period": [
            "New Kingdom, Ramesside",          # train
            "Neolithic Period",                # train (Prehistoric)
            "Late Period–Ptolemaic Period",    # range_check
            "First Intermediate Period",       # separate_analysis
            "Original: New Kingdom",           # excluded (copy)
        ],
        "Object Name": ["Scarab", "Arrowhead", "Amulet", "Stela", "Facsimile"],
        "Object Begin Date": [-1295, -4500, -664, -2150, -1479],
        "Object End Date": [-1070, -4000, -30, -2030, -1458],
    })


def structural_problems(labeled, original) -> list[str]:
    """Validation problems, ignoring class-size checks (the toy data is tiny)."""
    return [
        p for p in validate_labeled_dataset(labeled, original)
        if not p.startswith("classes")
    ]


def test_valid_dataset_has_no_structural_problems(original):
    labeled = build_labeled_dataset(original)
    assert structural_problems(labeled, original) == []


def test_columns_are_original_then_label_columns(original):
    labeled = build_labeled_dataset(original)
    assert list(labeled.columns) == list(original.columns) + list(LABEL_COLUMNS)


def test_roles_and_classes(original):
    labeled = build_labeled_dataset(original)
    assert labeled["record_role"].tolist() == [
        "train", "train", "range_check", "separate_analysis", "excluded",
    ]
    assert labeled["class_label"].tolist()[:2] == ["New Kingdom", "Prehistoric"]
    assert labeled["class_label"].iloc[2:].isna().all()


def test_original_data_is_not_modified(original):
    before = original.copy()
    build_labeled_dataset(original)
    pd.testing.assert_frame_equal(original, before)


def test_detects_missing_row(original):
    labeled = build_labeled_dataset(original).iloc[:-1]
    assert any("row count" in p for p in validate_labeled_dataset(labeled, original))


def test_detects_changed_original_column(original):
    labeled = build_labeled_dataset(original)
    labeled.loc[0, "Period"] = "Middle Kingdom"
    assert "original column changed: 'Period'" in structural_problems(labeled, original)


def test_detects_reordered_rows(original):
    labeled = build_labeled_dataset(original).iloc[::-1].reset_index(drop=True)
    assert any("Object IDs" in p for p in structural_problems(labeled, original))


def test_detects_invalid_class(original):
    labeled = build_labeled_dataset(original)
    labeled.loc[0, "class_label"] = "Atlantis"
    assert any("valid class" in p for p in structural_problems(labeled, original))


def test_detects_label_on_non_training_record(original):
    labeled = build_labeled_dataset(original)
    labeled.loc[2, "class_label"] = "Late Period"  # a range-check record
    assert any("non-training" in p for p in structural_problems(labeled, original))


def test_detects_unknown_role(original):
    labeled = build_labeled_dataset(original)
    labeled.loc[4, "record_role"] = "maybe"
    assert any("unknown record roles" in p for p in structural_problems(labeled, original))


def test_detects_missing_classes(original):
    """With only two classes present, the class checks must complain."""
    problems = validate_labeled_dataset(build_labeled_dataset(original), original)
    assert any(p.startswith("classes with no training records") for p in problems)
