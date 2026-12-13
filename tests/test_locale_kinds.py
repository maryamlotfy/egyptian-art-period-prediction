"""Tests for locale_kinds.py (Task 4.4)."""

import pandas as pd
import pytest

from locale_kinds import OTHER_KIND, locale_kind, locale_kinds


@pytest.mark.parametrize("locale, kind", [
    ("Palace of Amenhotep III", "palace"),
    ("Temple of Hatshepsut", "temple"),
    ("Tomb of Meketre (TT 280, MMA 1101)", "tomb"),
    ("Tomb of Siptah (KV 47)", "tomb"),
    ("Pyramid complex of Senwosret I", "pyramid"),
    ("Great Temple of the Aten", "temple"),
    ("Town manufactories", "settlement"),
    ("Senenmut Quarry", "quarry"),
    ("Cemetery", "cemetery"),
    # first keyword wins
    ("Cemetery south of pyramid below house A1:1", "cemetery"),
    ("Pyramid Temple of Senwosret I", "pyramid"),
    ("Workmen's Huts near KV 55 (site 18)", "settlement"),
    ("Tomb of Myt, Temple of Mentuhotep II", "tomb"),
    ("Cemetery south of pyramid (location not recorded)", "cemetery"),
    # no keyword
    ("Birabi", OTHER_KIND),
    ("Umm el-Qaab", OTHER_KIND),
    ("along the road between the Fayum and the Giza pyramids", OTHER_KIND),  # landmark
])
def test_locale_kind(locale, kind):
    assert locale_kind(locale) == kind


@pytest.mark.parametrize("placeholder", [
    "various", "NP", "No exact location recorded", "no exact location",
    "No exact find spot determined", "Location uncertain", " ", None, float("nan"),
])
def test_placeholders_and_missing_are_na(placeholder):
    assert locale_kind(placeholder) is pd.NA


def test_kind_never_contains_a_name():
    kinds = locale_kinds(pd.Series(["Palace of Amenhotep III", "Temple of Hatshepsut"]))
    assert kinds.tolist() == ["palace", "temple"]
