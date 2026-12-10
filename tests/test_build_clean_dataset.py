"""Tests for build_clean_dataset.py (Task 3.1 part)."""

import pandas as pd

from build_clean_dataset import TEXT_COLUMNS, add_normalized_text, clean_column_name


def make_data() -> pd.DataFrame:
    data = pd.DataFrame({column: ["x"] * 3 for column in TEXT_COLUMNS})
    data["Medium"] = ["Faience\r\n", None, "   "]
    data["Object Name"] = ["Sealing,", "Amulet", "amulet"]
    return data


def test_clean_column_name():
    assert clean_column_name("Object Name") == "object_name_clean"
    assert clean_column_name("Credit Line") == "credit_line_clean"


def test_add_normalized_text_adds_columns_and_keeps_originals():
    data = make_data()
    before = data.copy()
    result, summary = add_normalized_text(data)
    pd.testing.assert_frame_equal(data, before)               # input untouched
    pd.testing.assert_frame_equal(result[data.columns], before)  # originals kept
    assert result["medium_clean"].tolist()[0] == "Faience"
    assert result["medium_clean"].isna().tolist() == [False, True, True]
    assert result["object_name_clean"].tolist()[0] == "Sealing"
    assert set(summary.index) == set(TEXT_COLUMNS)
    assert summary.loc["Object Name", "distinct_keys_after"] == 2  # sealing, amulet
