"""Tests for title_text.py (Phase 4, Task 4.8)."""

import pandas as pd
import pytest

from title_text import (blocked_names, blocklist_pattern, clean_title_and_tags,
                        remove_blocked, remove_blocked_tags)

REIGN = pd.Series(["reign of Amenhotep III", "reign of Ramesses II", "reign of Hatshepsut",
                   "reign of Tutankhamun", None])
PATTERN = blocklist_pattern(blocked_names(REIGN))


@pytest.mark.parametrize("title, expected", [
    ("Ring Inscribed with the Throne Name of Amenhotep III",
     "ring inscribed with the throne name of"),
    ("Plaque From a Foundation Deposit of Ramesses IV", "plaque from a foundation deposit of"),
    ("Coin from a Ptolemaic hoard", "coin from a hoard"),
    ("Statuette, Middle Kingdom style", "statuette, style"),     # no "middle" left
    ("Scarab inscribed with the name Maatkare", "scarab inscribed with the name"),
    ("Ring, scarab, Queen Tiye", "ring, scarab, queen"),         # Task 4.8 audit name
    ("Relief with rays of the Aten", "relief with rays of the"),  # reign-specific god
    ("Statue of Amun", "statue of amun"),                        # gods are kept
    ("Scarab", "scarab"),
])
def test_remove_blocked(title, expected):
    assert remove_blocked(title, PATTERN) == expected


def test_remove_blocked_missing_and_empty():
    assert pd.isna(remove_blocked(None, PATTERN))
    assert pd.isna(remove_blocked("Hatshepsut", PATTERN))


def test_remove_blocked_does_not_cut_inside_words():
    # "roman" must not be removed from "romantic"; "tiye" not from other words.
    assert remove_blocked("Romantic scene", PATTERN) == "romantic scene"


@pytest.mark.parametrize("tags, expected", [
    ("Kings|Heads|MK-Kings", "kings|heads"),
    ("Cartouches|Nefertiti", "cartouches"),
    ("Tutankhamun|Heads", "heads"),
    ("Hieroglyphs|Human Figures", "hieroglyphs|human figures"),
])
def test_remove_blocked_tags(tags, expected):
    assert remove_blocked_tags(tags, PATTERN) == expected


def test_remove_blocked_tags_missing_and_all_blocked():
    assert pd.isna(remove_blocked_tags(None, PATTERN))
    assert pd.isna(remove_blocked_tags("MK-Kings|Tutankhamun", PATTERN))


def test_clean_title_and_tags_keeps_index_and_uses_no_reign_value():
    titles = pd.Series(["Scarab of Hatshepsut", "Jar"], index=[10, 11])
    tags = pd.Series(["Scarabs|MK-Kings", None], index=[10, 11])
    result = clean_title_and_tags(titles, tags, REIGN)
    assert result.index.tolist() == [10, 11]
    assert result["title_text"].tolist() == ["scarab of", "jar"]
    assert result["tags_text"].iloc[0] == "scarabs"
    assert pd.isna(result["tags_text"].iloc[1])
