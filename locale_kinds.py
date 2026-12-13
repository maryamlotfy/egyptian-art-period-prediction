"""Reduce a Locale to the *kind* of place, without its name (Phase 4, Task 4.4).

Locale names a find spot, often with a royal name: "Palace of Amenhotep III",
"Temple of Hatshepsut", "Tomb of Siptah (KV 47)". The name itself works like
a lookup table for the period (81 of the 96 Locales with >= 20 training
records are >= 95% one class), and a royal name reveals the period directly.
The student decided (Task 4.4, Option A) to keep only the kind of place:

    "Palace of Amenhotep III"            -> palace
    "Tomb of Meketre (TT 280, MMA 1101)" -> tomb
    "Cemetery south of pyramid"          -> cemetery

Rule: the kind whose keyword occurs **first** in the text wins (the head
noun usually comes first: "cemetery south of pyramid" is a cemetery,
"workmen's huts near KV 55" a settlement). Known limitation: "Teti pyramid
cemetery" becomes pyramid. A Locale with no keyword is ``other``;
placeholders ("various", "no exact location recorded", "NP") are missing.

This is a fixed rule that learns nothing from the data, so it cannot leak
information between folds.
"""

import re

import pandas as pd

OTHER_KIND = "other"

# kind -> regex (matched against the lower-case Locale).
LOCALE_KINDS: dict[str, str] = {
    "palace": r"palace",
    # Singular only: the one plural value, "along the road between the Fayum
    # and the Giza pyramids", names a landmark, not the find spot.
    "pyramid": r"pyramid\b",
    "temple": r"temple|chapel|sanctuary|shrine",
    "tomb": r"\btomb|\bkv ?\d|\btt ?\d|mastaba|burial|shaft|\bpit\b",
    "cemetery": r"cemetery|necropolis|grave",
    "settlement": r"house|town|village|settlement|huts|workshop|manufactor|magazine",
    "quarry": r"quarry",
}

# Locale values that look present but say "location not known" (found by
# inspecting the training records; compared lower-case after stripping).
LOCALE_PLACEHOLDERS: frozenset[str] = frozenset({
    "various", "unknown", "np", "no exact location", "no exact location recorded",
    "no exact find spot determined", "location uncertain",
})

_KIND_RE = re.compile("|".join(f"(?P<{kind}>{pattern})" for kind, pattern in LOCALE_KINDS.items()))


def locale_kind(locale: object) -> object:
    """Return the kind of place for one Locale value.

    Args:
        locale: One Locale value (raw or cleaned); may be missing.

    Returns:
        One of :data:`LOCALE_KINDS`, :data:`OTHER_KIND`, or ``pd.NA`` when
        the Locale is missing or a placeholder.
    """
    if not isinstance(locale, str):
        return pd.NA
    text = locale.strip().lower()
    if not text or text in LOCALE_PLACEHOLDERS:
        return pd.NA
    # The combined regex returns the leftmost match; lastgroup names its kind.
    match = _KIND_RE.search(text)
    return match.lastgroup if match else OTHER_KIND


def locale_kinds(locales: pd.Series) -> pd.Series:
    """Apply :func:`locale_kind` to a whole column (same index)."""
    return locales.map(locale_kind).astype("object")
