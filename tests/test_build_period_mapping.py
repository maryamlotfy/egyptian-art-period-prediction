"""Tests for the comparison logic in build_period_mapping.py."""

import pandas as pd

from build_period_mapping import build_mapping_table, label_changes


def test_status_name_differences_are_not_counted_as_changes():
    """'Multi-period' (old) and 'multi_era' (new) both mean 'no single label'."""
    period = pd.Series(["Late Period–Ptolemaic Period", "New Kingdom", "Unknown"])
    changes = label_changes(build_mapping_table(period))
    assert changes.empty


def test_real_changes_are_reported():
    period = pd.Series([
        "Twentieth Century; original New Kingdom",  # New Kingdom -> no label
        "Ramesside Period",                         # no label -> New Kingdom
    ])
    changes = label_changes(build_mapping_table(period)).set_index("period_normalized")
    assert changes.loc["Twentieth Century; original New Kingdom", "new_label"] == "no label"
    assert changes.loc["Ramesside Period", "legacy_label"] == "no label"
    assert changes.loc["Ramesside Period", "new_label"] == "New Kingdom"


def test_spelling_variants_are_merged_and_counted():
    period = pd.Series(["Late Period–Ptolemaic Period", "Late Period - Ptolemaic Period"])
    table = build_mapping_table(period)
    assert len(table) == 1
    assert table.loc[0, "n_records"] == 2
