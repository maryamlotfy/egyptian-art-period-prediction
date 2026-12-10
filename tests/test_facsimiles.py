"""Tests for facsimiles.py (Task 3.5). Examples are real catalogue texts."""

import pandas as pd
import pytest

from facsimiles import FACSIMILE_ROLE, detect_facsimiles, modeling_role


@pytest.mark.parametrize("name, medium", [
    ("Facsimile, Nakht (TT 52), ceiling", "Tempera on paper"),
    ("Facsimile, Djari (TT 366), laundry", "Ink on Paper"),            # ink, not tempera
    ("Facsimile, Khuenre", "Oil, canvas"),                             # caught by name
    ("Restored copy, Rekhmire (TT 100)", "Tempera on Paper"),
    ("Cattle, Inspection Scene, Qenamun (TT 93)", "Tempera on paper"),  # caught by medium
    ("Facsimile, statuette, Haremhab, KV 57", "Water color on paper"),
    ("Something", "Tempera on canvas"),
])
def test_detects_facsimiles(name, medium):
    assert detect_facsimiles(pd.Series([name]), pd.Series([medium])).tolist() == [True]


@pytest.mark.parametrize("name, medium", [
    ("Wall painting, Tomb of Sebekhotep", "Tempera paint on mud plaster"),  # ancient
    ("Shroud fragment, bearded man", "Linen, tempera paint"),               # ancient
    ("Panel painting, elderly man", "Tempera on sycomore wood"),            # ancient
    ("Scarab (in modern pendant)", "Glazed steatite, gold"),                # ancient + modern mount
    ("Crucible", "Baked mud"),
    (None, None),
])
def test_does_not_flag_ancient_objects(name, medium):
    assert detect_facsimiles(pd.Series([name]), pd.Series([medium])).tolist() == [False]


def test_modeling_role_moves_only_facsimiles():
    roles = pd.Series(["train", "excluded", "range_check", "train"])
    flags = pd.Series([True, True, False, False])
    result = modeling_role(roles, flags)
    assert result.tolist() == [FACSIMILE_ROLE, FACSIMILE_ROLE, "range_check", "train"]
    assert roles.tolist() == ["train", "excluded", "range_check", "train"]  # input untouched


def test_add_facsimiles_keeps_class_label():
    from build_clean_dataset import FACSIMILE_COLUMNS, add_facsimiles
    data = pd.DataFrame({
        "object_name_clean": ["Facsimile, Nakht (TT 52)", "Jar"],
        "medium_clean": ["Tempera on paper", "Pottery"],
        "record_role": ["train", "train"],
        "class_label": ["New Kingdom", "Middle Kingdom"],
    })
    result, facsimiles = add_facsimiles(data)
    assert all(column in result.columns for column in FACSIMILE_COLUMNS)
    assert result["modeling_role"].tolist() == [FACSIMILE_ROLE, "train"]
    assert result["class_label"].tolist() == ["New Kingdom", "Middle Kingdom"]
    assert result["record_role"].tolist() == ["train", "train"]
    assert len(facsimiles) == 1
