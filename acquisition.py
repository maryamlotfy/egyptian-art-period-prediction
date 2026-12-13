"""Reduce acquisition records to general categories (Phase 4, Task 4.5).

Credit Line and Excavation say *how* an object came to the Met, but their
full text also names the donor and the year, which identifies one accession
lot: 58 of the 106 Credit Lines with >= 20 training records come from a
single lot ("Gift of Helen Miller Gould, 1910"). The student decided (Task
4.5, Option A) to keep only the general part:

    Credit Line -> acquisition method
        "Rogers Fund, 1917"                         -> fund
        "Gift of Egypt Exploration Fund, 1907"      -> gift
        "Purchase, Edward S. Harkness Gift, 1926"   -> purchase
        "Theodore M. Davis Collection, Bequest of Theodore M. Davis, 1915" -> bequest

    Excavation -> excavator (who dug, without the season)
        "MMA excavations, 1920"        -> MMA
        "EEF excavations 1896–97"      -> EEF
        "Carnarvon/Carter, 1906–1911"  -> Carnarvon/Carter

Both are fixed rules that learn nothing from the data, so they cannot leak
information between folds.

Known limitations: "fund" covers both purchases and excavation shares paid
by a museum fund (Rogers Fund); excavator spellings are not merged ("EEF"
and "Egypt Exploration Fund" stay two values).
"""

import re

import pandas as pd

GIFT = "gift"
BEQUEST = "bequest"
PURCHASE = "purchase"
FUND = "fund"
MUSEUM_ACCESSION = "museum_accession"
OTHER_METHOD = "other"

# (method, regex) checked in this order against the lower-case Credit Line;
# the first match wins. The leading phrase decides first, so
# "Gift of Egypt Exploration Fund" is a gift, not a fund, and
# "Purchase, Edward S. Harkness Gift" is a purchase, not a gift.
ACQUISITION_RULES: tuple[tuple[str, str], ...] = (
    (MUSEUM_ACCESSION, r"^museum accession"),
    (GIFT, r"^(anonymous )?gift\b"),
    (PURCHASE, r"^purchase"),
    (BEQUEST, r"\bbequest"),
    (FUND, r"\bfunds?\b"),
    (PURCHASE, r"\bpurchas"),
    (GIFT, r"\bgift\b"),
)
_COMPILED_RULES = tuple((method, re.compile(pattern)) for method, pattern in ACQUISITION_RULES)

# Everything from the word "excavation(s)" (or a misspelling such as
# "excavaions"), or from the first comma or digit, is not the excavator.
_EXCAVATOR_END_RE = re.compile(r"\bexcava\w*|,|\d")


def acquisition_method(credit_line: object) -> object:
    """Return the acquisition method for one Credit Line.

    Returns:
        One of gift, bequest, purchase, fund, museum_accession, other;
        ``pd.NA`` when the Credit Line is missing or empty.
    """
    if not isinstance(credit_line, str) or not credit_line.strip():
        return pd.NA
    text = credit_line.strip().lower()
    for method, pattern in _COMPILED_RULES:
        if pattern.search(text):
            return method
    return OTHER_METHOD


def excavator(excavation: object) -> object:
    """Return who excavated, without the season, for one Excavation value.

    Returns:
        The excavator text (e.g. "MMA", "Petrie/Carter"); ``pd.NA`` when the
        value is missing or nothing is left after removing the season.
    """
    if not isinstance(excavation, str):
        return pd.NA
    name = _EXCAVATOR_END_RE.split(excavation, maxsplit=1)[0]
    name = " ".join(name.split()).strip(" /-&")
    return name if name else pd.NA


def acquisition_methods(credit_lines: pd.Series) -> pd.Series:
    """Apply :func:`acquisition_method` to a whole column (same index)."""
    return credit_lines.map(acquisition_method).astype("object")


def excavators(excavations: pd.Series) -> pd.Series:
    """Apply :func:`excavator` to a whole column (same index)."""
    return excavations.map(excavator).astype("object")
