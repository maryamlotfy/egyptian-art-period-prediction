"""Phase 3, Task 3.6: find training labels that their own date text contradicts.

Dates are never features (they encode the target). They are used here only
to check label quality. The *text* field ``Object Date`` is used, not the
numeric ``Object Begin Date`` / ``Object End Date``: in the training records
the numeric end date disagrees with the text in 13,850 cases (often it simply
repeats the begin date), and the numeric fields contain entry errors such as
-300 for "300,000 B.C." and -6 for "6th century" (see METHODOLOGY.md §3.6).

A training record is a *label doubt* if

* ``outside_class``: its Object Date lies entirely outside the class's date
  range, or, for a date with "A or B" alternatives, the midpoint of one
  alternative is outside it, or
* ``modern_date``: its Object Date is modern (e.g. "early 20th century").

Records whose date text cannot be read (centuries, BCE–CE spans) are not
judged; they are never flagged.
"""

import re

import pandas as pd

LABEL_DOUBT_ROLE = "label_doubt"
DOUBT_REASONS: tuple[str, ...] = ("outside_class", "modern_date")

# Class date ranges (negative = BCE) following the Met's own chronology, as
# written in the most common full-period Object Date of each class (e.g. New
# Kingdom "ca. 1550–1070", Late Period "664–332 BCE").
CLASS_DATE_RANGES: dict[str, tuple[int, int]] = {
    "Prehistoric": (-400_000, -3900),
    "Predynastic": (-4500, -2960),
    "Early Dynastic": (-3100, -2649),
    "Old Kingdom": (-2649, -2100),
    "Middle Kingdom": (-2030, -1640),
    "Second Intermediate Period": (-1640, -1550),
    "New Kingdom": (-1550, -1070),
    "Third Intermediate Period": (-1070, -664),
    "Late Period": (-664, -332),
    "Ptolemaic Period": (-332, -30),
    "Roman Period": (-30, 364),
}

# Years of slack at each end: "ca." dates and boundary reigns may cross a
# conventional period boundary by a few decades without being wrong.
TOLERANCE_YEARS = 100

_BCE_RE = re.compile(r"b\.?\s?c", re.IGNORECASE)
_CE_RE = re.compile(r"\bce\b|a\.\s?d\.", re.IGNORECASE)
_UNREADABLE_RE = re.compile(r"century|millennium", re.IGNORECASE)
_YEAR_RE = re.compile(r"\d{2,6}")
_ALTERNATIVE_RE = re.compile(r"\s+or\s+", re.IGNORECASE)
_MODERN_RE = re.compile(r"\b(?:1[6-9]|20)th century\b|\b(?:1[6-9]|20)\d\d\b", re.IGNORECASE)


def year_span(text: str) -> tuple[int, int] | None:
    """Earliest and latest year in one date text; None if it cannot be read.

    Example:
        >>> year_span("ca. 1479–1425 BCE")
        (-1479, -1425)
        >>> year_span("ca. 300,000–90,000 B.C.")
        (-300000, -90000)
        >>> year_span("1st century CE") is None
        True
    """
    text = text.replace(",", "")
    is_bce, is_ce = bool(_BCE_RE.search(text)), bool(_CE_RE.search(text))
    if _UNREADABLE_RE.search(text) or is_bce == is_ce:  # neither, or a BCE–CE span
        return None
    years = [int(year) for year in _YEAR_RE.findall(text)]
    if not years:
        return None
    if is_bce:
        years = [-year for year in years]
    return min(years), max(years)


def is_modern_date(text: str) -> bool:
    """True for a modern date such as "early 20th century" (not BCE)."""
    return bool(_MODERN_RE.search(text)) and not _BCE_RE.search(text)


def date_doubt_reason(object_date: object, class_label: object) -> str | None:
    """Why the date text contradicts the class, or None if it does not.

    Each "A or B" alternative is checked on its own, by its midpoint, so
    "ca. 1981–1640 B.C. or ca. 1186–1070 B.C." is a doubt for New Kingdom:
    the first alternative is Middle Kingdom.

    Example:
        >>> date_doubt_reason("ca. 1295–1070 B.C.", "Middle Kingdom")
        'outside_class'
        >>> date_doubt_reason("ca. 1981–1975 B.C.", "Middle Kingdom") is None
        True
    """
    if not isinstance(object_date, str) or class_label not in CLASS_DATE_RANGES:
        return None
    if is_modern_date(object_date):
        return "modern_date"
    low, high = CLASS_DATE_RANGES[class_label]
    low, high = low - TOLERANCE_YEARS, high + TOLERANCE_YEARS
    alternatives = _ALTERNATIVE_RE.split(object_date)
    for alternative in alternatives:
        span = year_span(alternative)
        if span is None:
            continue
        if len(alternatives) > 1:
            # An explicit alternative ("... or ...") is a claim that the object
            # may belong elsewhere: doubt it if its midpoint is outside.
            midpoint = (span[0] + span[1]) / 2
            if not low <= midpoint <= high:
                return "outside_class"
        elif span[1] < low or span[0] > high:
            return "outside_class"
    return None


def date_doubts(object_date: pd.Series, class_label: pd.Series) -> pd.Series:
    """:func:`date_doubt_reason` for every record (missing where no doubt)."""
    reasons = [date_doubt_reason(d, c) for d, c in zip(object_date, class_label)]
    return pd.Series(reasons, index=object_date.index, dtype="string")
