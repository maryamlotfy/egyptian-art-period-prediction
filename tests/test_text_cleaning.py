"""Unit tests for text_cleaning.py, using real values from the Met data."""

import math

import pandas as pd
import pytest

from text_cleaning import normalize_column, normalize_text, text_change_summary, text_key


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Faience", "Faience"),                                  # already clean
        ("Faience\r\n", "Faience"),                              # hidden line break
        ("  Blue  faience ", "Blue faience"),                    # spaces
        ("Sealing, Amenhotep III, Nebmaatre,", "Sealing, Amenhotep III, Nebmaatre"),
        ("Boat, kitchen, Meketre;", "Boat, kitchen, Meketre"),
        ("Upper Egypt, Thebes,", "Upper Egypt, Thebes"),
        ("Lintel with an &lt;em&gt;ankh&lt;/em&gt; sign", "Lintel with an ankh sign"),
        ("Wood (<em>Ficus sycomorus</em>?)", "Wood (Ficus sycomorus?)"),
        # Kept on purpose: capitals, full stops, internal punctuation, pipes
        ("O.K. Hill Court no 1.", "O.K. Hill Court no 1."),
        ("Wood, paint, gold leaf.", "Wood, paint, gold leaf."),
        ("From|Probably from", "From|Probably from"),
        ("H. 11 × W. 3.8 cm (4 5/16 × 1 1/2 in.)", "H. 11 × W. 3.8 cm (4 5/16 × 1 1/2 in.)"),
    ],
)
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


@pytest.mark.parametrize("raw", [None, math.nan, pd.NA, "", "   ", "\r\n", ",;"])
def test_missing_or_empty_becomes_na(raw):
    assert normalize_text(raw) is pd.NA


def test_normalize_is_idempotent():
    once = normalize_text("Sealing,  Amenhotep III,\r\n")
    assert normalize_text(once) == once


@pytest.mark.parametrize(
    "a, b",
    [
        ("Basalt", "basalt"),
        ("Blue Faience", "Blue faience."),
        ("Amulet, Ba Bird", "Amulet, ba bird"),
        ("Alexandria Region", "Alexandria region "),
    ],
)
def test_text_key_merges_case_and_stop_variants(a, b):
    assert text_key(a) == text_key(b)


def test_text_key_keeps_different_values_apart():
    assert text_key("Faience") != text_key("Blue faience")


def test_text_key_of_missing_is_na():
    assert text_key(None) is pd.NA


def test_normalize_column_and_summary():
    original = pd.Series(["Basalt", "basalt\r\n", None, "   ", "Granite"])
    cleaned = normalize_column(original)
    assert cleaned.tolist()[:2] == ["Basalt", "basalt"]
    assert cleaned.isna().tolist() == [False, False, True, True, False]
    summary = text_change_summary(original, cleaned)
    assert summary["values_changed"] == 2          # "basalt\r\n" and "   "
    assert summary["became_missing"] == 1          # "   "
    assert summary["distinct_before"] == 4
    assert summary["distinct_after"] == 3          # Basalt, basalt, Granite
    assert summary["distinct_keys_after"] == 2     # basalt, granite
