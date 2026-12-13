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


def test_add_object_types():
    from build_clean_dataset import OBJECT_TYPE_COLUMNS, add_object_types
    data = pd.DataFrame({
        "object_name_clean": ["Beads", "bead", "Relief fragment", "Head of Akhenaten", None],
        "Reign": ["reign of Akhenaten", None, None, None, None],
        "record_role": ["train", "train", "train", "excluded", "train"],
    })
    result, summary = add_object_types(data)
    assert all(column in result.columns for column in OBJECT_TYPE_COLUMNS)
    assert result["object_type"].tolist() == ["bead", "bead", "relief", "head", "unknown"]
    assert summary.loc["bead", "n_records"] == 2
    assert summary.loc["head", "n_train"] == 0
    assert summary["cum_pct_train"].iloc[-1] == 100.0


def test_add_materials():
    from build_clean_dataset import MATERIAL_COLUMNS, add_materials
    data = pd.DataFrame({
        "medium_clean": ["Limestone, paint", "Bronze or copper alloy", None, "Faience"],
        "record_role": ["train", "train", "train", "excluded"],
    })
    result, summary = add_materials(data)
    assert all(column in result.columns for column in MATERIAL_COLUMNS)
    assert result["primary_material"].tolist() == ["limestone", "copper alloy", "unknown", "faience"]
    assert summary.loc["paint", "n_records_named"] == 1
    assert summary.loc["paint", "n_records_primary"] == 0
    assert summary.loc["faience", "n_train_primary"] == 0


def test_add_dimensions():
    from build_clean_dataset import DIMENSION_COLUMNS, add_dimensions
    data = pd.DataFrame({"dimensions_clean": ["H. 11 × W. 3.8 cm", None, "N.A."]})
    result, summary = add_dimensions(data)
    assert all(column in result.columns for column in DIMENSION_COLUMNS)
    assert result["dim_height_cm"].tolist()[0] == 11.0
    assert result["dim_parse_status"].tolist() == ["parsed", "missing", "no_measurement"]
    assert summary.loc["dim_height_cm", "count"] == 1
    assert summary.loc["status: missing", "count"] == 1


def test_add_title_text():
    from build_clean_dataset import TITLE_TEXT_COLUMNS, add_title_text
    data = pd.DataFrame({
        "title_clean": ["Scarab of Akhenaten", "Jar", "Coin from a Ptolemaic hoard"],
        "tags_clean": ["Scarabs|MK-Kings", None, "Coins"],
        "Reign": ["reign of Akhenaten", None, None],
        "modeling_role": ["train", "train", "excluded"],
    })
    result, summary = add_title_text(data)
    assert all(column in result.columns for column in TITLE_TEXT_COLUMNS)
    assert result["title_text"].tolist() == ["scarab of", "jar", "coin from a hoard"]
    assert result["tags_text"].tolist()[0::2] == ["scarabs", "coins"]
    assert summary.loc["title_text", "n_with_blocked_word"] == 2
    assert summary.loc["title_text", "n_train_with_blocked_word"] == 1
    assert summary.loc["tags_text", "n_with_blocked_word"] == 1
    assert data.columns.tolist() == ["title_clean", "tags_clean", "Reign", "modeling_role"]
