"""Text utilities for the Met ``Period`` field (Phase 2, label construction).

The Period field is free text written by many cataloguers over many years.
Before any period can be mapped to a class label, we need to:

1. **Normalize** the text so that visually identical strings compare equal
   (line breaks, double spaces, four different dash characters).
2. **Describe its structure**: is it a single period, a range, an
   alternative ("A or B"), an uncertain attribution, a modern copy, or no
   date at all?

This module only *describes* Period strings. It deliberately does not
assign class labels; that is the job of the mapping rules (Task 2.2).
"""

import re
import unicodedata

import pandas as pd

# --- Normalization -----------------------------------------------------------

# Dash characters used as range separators in the Met data:
# U+2013 en dash (standard), U+2012 figure dash, "--", and plain hyphens.
_RANGE_DASH_RE = re.compile(r"\s*(?:--|[–‒])\s*")

# A plain hyphen between two words is also used as a range separator
# ("Persian-Ptolemaic Period", "Middle-New Kingdom"), except inside
# genuine compound words: "post-Amarna", "pre-Dynastic", and names that start
# with a single letter, such as the Nubian cultures "A-Group" and "C-Group".
_HYPHEN_RANGE_RE = re.compile(
    r"(?<!\bpost)(?<!\bpre)(?<!\b[a-z])\s*-\s*", re.IGNORECASE
)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_period_text(text: object) -> str:
    """Return a cleaned, comparable version of a raw Period string.

    Changes made (and nothing else; spelling and case are left untouched so
    that typos stay visible for the mapping step):

    * Unicode NFC normalization.
    * Line breaks, tabs and repeated spaces collapse to a single space.
    * Every range separator (en dash, figure dash, ``--``, word hyphen,
      with or without surrounding spaces) becomes a single en dash ``–``.
    * Stray leading/trailing quotes and whitespace are removed.

    Args:
        text: A raw Period value; may be ``NaN`` or ``None``.

    Returns:
        The normalized string, or ``""`` for missing values.

    Example:
        >>> normalize_period_text("Late Period - Ptolemaic Period\\r\\n")
        'Late Period–Ptolemaic Period'
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = unicodedata.normalize("NFC", str(text))
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip().strip("'\"").strip()
    cleaned = _RANGE_DASH_RE.sub("–", cleaned)
    cleaned = _HYPHEN_RANGE_RE.sub("–", cleaned)
    return cleaned


# --- Structural flags ---------------------------------------------------------

_UNDATED_RE = re.compile(
    r"^(unknown|uncertain|dates? being researched)\b", re.IGNORECASE
)
_MODERN_RE = re.compile(
    r"twentieth century|19th century|\bmodern\b|\boriginal\b", re.IGNORECASE
)
# "A and B" ("Roman Period and Islamic Period") also spans two periods;
# "and later" is an open bound, not a range.
_RANGE_RE = re.compile(r"–|\bto\b|\band\b(?! later\b)", re.IGNORECASE)
_OPEN_BOUND_RE = re.compile(
    r"\b(or|and|possibly|probably) (later|earlier)\b|\blater than\b",
    re.IGNORECASE,
)
_ALTERNATIVE_RE = re.compile(r"\bor\b(?! (later|earlier)\b)", re.IGNORECASE)
_UNCERTAIN_RE = re.compile(
    r"\?|\b(probably|possibly|perhaps)\b|\(/\)", re.IGNORECASE
)
_REUSE_RE = re.compile(r"\breused\b", re.IGNORECASE)

# Order matters: the first matching category becomes the primary category.
STRUCTURE_CATEGORIES: tuple[str, ...] = (
    "undated",
    "modern_or_copy",
    "range",
    "alternative",
    "open_bound",
    "uncertain",
    "single",
)


def period_structure_flags(normalized: str) -> dict[str, bool]:
    """Describe the structure of one *normalized* Period string.

    The flags are independent: one string can be both a range and uncertain
    (e.g. "Third Intermediate Period–Late Period ?").

    Args:
        normalized: Output of :func:`normalize_period_text`.

    Returns:
        A dict of boolean flags:

        * ``is_undated``: "Unknown", "Uncertain", "Date being researched",
          or empty.
        * ``is_modern_or_copy``: a modern object or a copy of an ancient one
          ("Twentieth Century; original New Kingdom", "Modern (model)").
        * ``has_range``: spans from one period to another ("A–B", "A to B",
          "A and B").
        * ``has_alternative``: either one period or another ("A or B").
        * ``has_open_bound``: open-ended ("or later", "later than").
        * ``is_uncertain``: "?", "probably", "possibly", "perhaps".
        * ``has_reuse``: object made in one period and reused in another.
    """
    return {
        "is_undated": normalized == "" or bool(_UNDATED_RE.search(normalized)),
        "is_modern_or_copy": bool(_MODERN_RE.search(normalized)),
        "has_range": bool(_RANGE_RE.search(normalized)),
        "has_alternative": bool(_ALTERNATIVE_RE.search(normalized)),
        "has_open_bound": bool(_OPEN_BOUND_RE.search(normalized)),
        "is_uncertain": bool(_UNCERTAIN_RE.search(normalized)),
        "has_reuse": bool(_REUSE_RE.search(normalized)),
    }


def primary_structure_category(flags: dict[str, bool]) -> str:
    """Collapse the structure flags into one category for summary tables.

    Categories are checked in the order of :data:`STRUCTURE_CATEGORIES`, so
    a modern copy of a New Kingdom range counts as ``modern_or_copy``.

    Args:
        flags: Output of :func:`period_structure_flags`.

    Returns:
        One of :data:`STRUCTURE_CATEGORIES`.
    """
    flag_for_category = {
        "undated": "is_undated",
        "modern_or_copy": "is_modern_or_copy",
        "range": "has_range",
        "alternative": "has_alternative",
        "open_bound": "has_open_bound",
        "uncertain": "is_uncertain",
    }
    for category, flag in flag_for_category.items():
        if flags[flag]:
            return category
    return "single"
