"""Unit tests for period_text.py, using real Period strings from the Met data.

Run from the project root:
    .venv/bin/python -m pytest
"""

import math

import pytest

from period_text import (
    normalize_period_text,
    period_structure_flags,
    primary_structure_category,
)

# --- normalize_period_text ---------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        # Missing values become an empty string
        (None, ""),
        (math.nan, ""),
        # Trailing Windows line breaks and repeated spaces
        ("New Kingdom\r\n", "New Kingdom"),
        ("Middle  Kingdom", "Middle Kingdom"),
        # Four different range separators all become one en dash
        ("Late Period–Ptolemaic Period", "Late Period–Ptolemaic Period"),
        ("Late Period - Ptolemaic Period", "Late Period–Ptolemaic Period"),
        ("Late Period– Ptolemaic Period", "Late Period–Ptolemaic Period"),
        ("Ptolemaic‒Roman Period", "Ptolemaic–Roman Period"),  # figure dash
        ("Ptolemaic Period--Roman Period", "Ptolemaic Period–Roman Period"),
        ("Persian-Ptolemaic Period", "Persian–Ptolemaic Period"),
        # A hyphen inside a compound word is NOT a range
        ("New Kingdom, post-Amarna Period", "New Kingdom, post-Amarna Period"),
        ("A-Group", "A-Group"),  # Nubian culture name, not a range
        ("C-Group", "C-Group"),
        # Stray leading quote
        ("'Late Period, Saite?", "Late Period, Saite?"),
        # Spelling and case are deliberately left alone
        ("New KIngdom", "New KIngdom"),
        ("Third Intermeidate–Late Period", "Third Intermeidate–Late Period"),
    ],
)
def test_normalize_period_text(raw, expected):
    assert normalize_period_text(raw) == expected


def test_normalize_is_idempotent():
    """Normalizing twice must give the same result as normalizing once."""
    once = normalize_period_text("Middle Kingdom- Second Intermediate Period\r\n")
    assert normalize_period_text(once) == once


# --- period_structure_flags / primary_structure_category ---------------------


def category(raw: str) -> str:
    """Helper: raw string -> primary structure category."""
    return primary_structure_category(period_structure_flags(normalize_period_text(raw)))


@pytest.mark.parametrize(
    "raw, expected_category",
    [
        ("New Kingdom", "single"),
        ("New Kingdom, Ramesside", "single"),
        ("New Kingdom, post-Amarna Period", "single"),
        ("A-Group", "single"),
        ("Late Period–Ptolemaic Period", "range"),
        ("Late New Kingdom to early Third Intermediate Period", "range"),
        ("Roman Period and Islamic Period", "range"),
        ("Ptolemaic or Roman Period", "alternative"),
        ("Third Intermediate Period or later", "open_bound"),
        ("Roman Period and later", "open_bound"),
        ("New Kingdom, Ramesside, later than", "open_bound"),
        ("Late Period ?", "uncertain"),
        ("Probably Late Period", "uncertain"),
        ("Middle Kingdom (/)", "uncertain"),
        ("Unknown", "undated"),
        ("Date being researched", "undated"),
        ("", "undated"),
        ("Twentieth Century; original New Kingdom", "modern_or_copy"),
        ("Original: New Kingdom", "modern_or_copy"),
        ("Modern (model); Old Kingdom (original)", "modern_or_copy"),
    ],
)
def test_primary_structure_category(raw, expected_category):
    assert category(raw) == expected_category


def test_flags_are_independent():
    """A range can also be uncertain; both flags must be set."""
    flags = period_structure_flags(
        normalize_period_text("Third Intermediate Period–Late Period ?")
    )
    assert flags["has_range"] and flags["is_uncertain"]
    assert not flags["has_alternative"]


def test_or_later_is_not_an_alternative():
    flags = period_structure_flags("Late Period or later")
    assert flags["has_open_bound"]
    assert not flags["has_alternative"]


def test_reuse_flag():
    flags = period_structure_flags(
        normalize_period_text(
            "Middle Kingdom–Early New Kingdom; reused Third Intermediate Period"
        )
    )
    assert flags["has_reuse"] and flags["has_range"]
