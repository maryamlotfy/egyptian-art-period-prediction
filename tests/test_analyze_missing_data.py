"""Tests for analyze_missing_data.py (Task 3.7)."""

import pandas as pd
import pytest

from analyze_missing_data import (column_missingness, cramers_v, is_missing,
                                  missingness_by_class)


def test_is_missing_finds_hidden_values():
    values = pd.Series(["Thebes", None, "various", "Undetermined", "|", "||", "", "N.A."])
    assert is_missing(values).tolist() == [False, True, True, True, True, True, True, True]


def test_is_missing_keeps_real_values_and_numbers():
    assert not is_missing(pd.Series(["Unknown provenance, said Thebes"])).any()
    assert is_missing(pd.Series([1926.0, float("nan")])).tolist() == [False, True]


def test_column_missingness_splits_nan_and_hidden():
    data = pd.DataFrame({"a": ["x", None, "various", "y"]})
    row = column_missingness(data).loc["a"]
    assert row["pct_nan"] == 25.0
    assert row["pct_hidden"] == 25.0
    assert row["pct_missing_total"] == 50.0
    assert row["n_unique"] == 2


def test_cramers_v_extremes():
    labels = pd.Series(["A", "A", "B", "B"])
    assert cramers_v(pd.Series([True, True, False, False]), labels) == pytest.approx(1.0)
    assert cramers_v(pd.Series([True, False, True, False]), labels) == pytest.approx(0.0)
    assert cramers_v(pd.Series([True] * 4), labels) == 0.0  # constant indicator


def test_missingness_by_class():
    indicators = pd.DataFrame({"x": [True, True, False, False]})
    labels = pd.Series(["New Kingdom", "New Kingdom", "Roman Period", "Roman Period"])
    table = missingness_by_class(indicators, labels)
    assert table.loc["x", "all"] == 50.0
    assert table.loc["x", "New Kingdom"] == 100.0
    assert table.loc["x", "Roman Period"] == 0.0
    assert table.loc["x", "cramers_v"] == 1.0
    assert pd.isna(table.loc["x", "Middle Kingdom"])  # class absent from the data
