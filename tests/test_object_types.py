"""Unit tests for object_types.py, using real Object Names from the Met data."""

import pandas as pd
import pytest

from object_types import (
    SUPPLEMENTARY_ROYAL_NAMES,
    _royal_name_pattern,
    build_singular_map,
    candidate_object_type,
    extract_object_types,
    royal_names_from_reign,
)

REIGN = pd.Series([
    "reign of Amenhotep III",
    "Joint reign of Hatshepsut and Thutmose III",
    "reign of Akhenaten",
    "High Priest of Amun",          # not a royal name: must not be collected
    "Horus name",
    "Ptolemy VI or Ptolemy VIII",
    "reign of Senwosret III",
    "reign of Amenemhat III",
    None,
])
PATTERN = _royal_name_pattern(royal_names_from_reign(REIGN) | SUPPLEMENTARY_ROYAL_NAMES)


def test_royal_names_from_reign():
    names = royal_names_from_reign(REIGN)
    assert {"amenhotep", "hatshepsut", "thutmose", "akhenaten", "ptolemy", "senwosret"} <= names
    assert not {"reign", "joint", "high", "priest", "amun", "horus"} & names


@pytest.mark.parametrize(
    "name, expected_type, fragment, model, royal",
    [
        ("Scarab", "scarab", False, False, False),
        ("Amulet, Isis, standing", "amulet", False, False, False),
        ("Relief fragment", "relief", True, False, False),
        ("Relief fragments (47)", "relief", True, False, False),
        ("Fragment of a relief", "relief", True, False, False),
        ("Fragment", "fragment", True, False, False),
        ("Model boat", "boat", False, True, False),
        ("Model, offering, procession", "model", False, True, False),
        ("Model tableware (part of set of 71 objects)", "tableware", False, True, False),
        ("Inlay fragment (1 of 20)", "inlay", True, False, False),
        ("Vessel (?) fragments", "vessel", True, False, False),
        ("Head of Akhenaten, blue crown", "head", False, False, True),
        ("Ptolemy, menat, cartouche, pendant", "menat", False, False, True),
        ("Head of Akhenaten or Nefertiti", "head", False, False, True),
        ("Upper Part of a Seated Statue of Pharaoh Senwosret III or Amenemhat III",
         "upper part of a seated statue of pharaoh", False, False, True),
        # Gods and ordinary words are kept
        ("Isis nursing Horus", "isis nursing horus", False, False, False),
        ("high-shouldered jar, unpierced lugs", "high-shouldered jar", False, False, False),
        ("priest, jar, libation", "priest", False, False, False),
        # Missing name
        (None, "unknown", False, False, False),
    ],
)
def test_candidate_object_type(name, expected_type, fragment, model, royal):
    result = candidate_object_type(name, PATTERN)
    assert result == {"object_type": expected_type, "is_fragment": fragment,
                      "is_model": model, "had_royal_name": royal}


def test_build_singular_map():
    types = pd.Series(["beads", "bead", "earrings", "earring", "glass", "tweezers"])
    mapping = build_singular_map(types)
    assert mapping == {"beads": "bead", "earrings": "earring"}  # no singular for tweezers


def test_extract_object_types_end_to_end():
    names = pd.Series(["Beads", "bead", "Relief fragments", "Head of Akhenaten", None])
    result = extract_object_types(names, REIGN)
    assert result["object_type"].tolist() == ["bead", "bead", "relief", "head", "unknown"]
    assert result["object_is_fragment"].tolist() == [False, False, True, False, False]
    assert result["object_name_had_royal_name"].tolist() == [False, False, False, True, False]
    assert result.index.equals(names.index)


def test_no_royal_name_survives_in_types():
    names = pd.Series(["Head of Akhenaten", "Scarab of Amenhotep III",
                       "Cylinder seal with Nimaatre (Amenemhat III)"])
    types = extract_object_types(names, REIGN)["object_type"]
    assert not types.str.contains("akhenaten|amenhotep|nimaatre|amenemhat").any()
