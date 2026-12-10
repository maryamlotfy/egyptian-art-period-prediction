"""Unit tests for materials.py, using real Medium values from the Met data."""

import pandas as pd
import pytest

from materials import (
    MATERIALS,
    SURFACE,
    describe_medium,
    extract_materials,
    find_materials,
    unmatched_parts,
)


def names(medium):
    return [m.name for m in find_materials(medium)]


@pytest.mark.parametrize(
    "medium, expected",
    [
        ("Faience", ["faience"]),
        ("Blue faience", ["faience"]),                       # colour ignored
        ("Limestone, paint", ["limestone", "paint"]),
        ("Travertine (Egyptian alabaster)", ["travertine"]),  # synonym once
        ("Bronze or copper alloy", ["copper alloy"]),
        ("Cupreous metal", ["copper alloy"]),
        ("Wood, gesso, paint, gold leaf", ["wood", "gesso", "paint", "gilding"]),
        ("Gold", ["gold"]),
        ("glazed steatite", ["glaze", "steatite"]),
        ("Pottery and ink, paint", ["pottery", "ink", "paint"]),
        ("Indurated limestone", ["limestone"]),
        ("Tempera on paper", ["paint", "paper"]),
        ("Sycomore wood, stucco, paint", ["wood", "plaster", "paint"]),
        ("Ivory or bone", ["ivory", "bone"]),
        ("Pale green", []),
        (None, []),
    ],
)
def test_find_materials(medium, expected):
    assert names(medium) == expected


@pytest.mark.parametrize(
    "medium, expected",
    [
        # Regression tests: these spellings were broken once during development
        ("Granodiorite", "granodiorite"),
        ("Granodriorite", "granodiorite"),
        ("Diorite", "diorite"),
        ("Lapis lazuli", "lapis lazuli"),
        ("Lapis-lazuli", "lapis lazuli"),
        ("Lapis", "lapis lazuli"),
        ("Lapiz lazuli", "lapis lazuli"),
        ("Limestone", "limestone"),     # "stone" inside must not add generic stone
    ],
)
def test_spelling_variants(medium, expected):
    assert names(medium) == [expected]


@pytest.mark.parametrize(
    "medium, primary, family",
    [
        ("Limestone, paint", "limestone", "stone"),
        ("Pottery and ink, paint", "pottery", "ceramic"),
        ("Paint, wood", "wood", "plant"),            # surface never primary...
        ("Gold leaf", "gilding", "surface"),         # ...unless it is all there is
        ("Faience, gold, carnelian", "faience", "faience"),
        ("Tempera on paper", "paper", "modern"),
        ("Pale green", "unknown", "unknown"),
        (None, "unknown", "unknown"),
    ],
)
def test_primary_material(medium, primary, family):
    result = describe_medium(medium)
    assert (result["primary_material"], result["primary_material_family"]) == (primary, family)


@pytest.mark.parametrize(
    "medium, uncertain",
    [
        ("Bronze or copper alloy", False),     # Met wording for one material
        ("Ivory or bone", True),               # real doubt
        ("Steatite or serpentinite", True),
        ("Carnelian (?)", True),
        ("Faience", False),
    ],
)
def test_uncertainty(medium, uncertain):
    assert describe_medium(medium)["medium_is_uncertain"] is uncertain


def test_flags():
    result = describe_medium("Wood, gesso, paint, gold leaf, ink")
    assert result["has_paint"] and result["has_ink"] and result["has_gilding"]
    assert not result["has_glaze"]
    assert result["n_materials"] == 5
    assert describe_medium("Limestone, paint (mostly modern)")["medium_mentions_modern"]


def test_vocabulary_is_consistent():
    assert len({m.name for m in MATERIALS}) == len(MATERIALS)    # unique names
    for material in MATERIALS:
        assert (material.role == SURFACE) == (material.family == SURFACE)


def test_extract_materials_aligned_and_cached():
    medium = pd.Series(["Faience", None, "Faience", "Wood, paint"], index=[10, 11, 12, 13])
    result = extract_materials(medium)
    assert result.index.tolist() == [10, 11, 12, 13]
    assert result["primary_material"].tolist() == ["faience", "unknown", "faience", "wood"]
    assert result["materials"].isna().tolist() == [False, True, False, False]


def test_unmatched_parts():
    medium = pd.Series(["Faience, pale green", "Pale green", "Wood"])
    assert unmatched_parts(medium).to_dict() == {"pale green": 2}
