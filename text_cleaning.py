"""General text normalization for the Met's free-text fields (Phase 3, Task 3.1).

Two levels of cleaning are provided on purpose:

* :func:`normalize_text` gives a **display-clean** value: formatting problems
  are fixed, but capitalisation and full stops are kept, so the text still
  reads correctly in reports ("O.K. Hill Court", "Wood, paint, gold leaf.").
* :func:`text_key` gives a **matching key** for grouping categories:
  lower-case and without a trailing full stop, so "Basalt" and "basalt." are
  recognised as the same value.

The original columns are never overwritten; cleaned values go into new
``<column>_clean`` columns (see build_clean_dataset.py).
"""

import html
import re
import unicodedata

import pandas as pd

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
# Separators left dangling at the end of a value ("Sealing,", "Boat, Meketre;").
# A full stop is NOT removed here: it can belong to an abbreviation ("O.K.").
_TRAILING_SEPARATOR_RE = re.compile(r"[\s,;:]+$")
_TRAILING_STOP_RE = re.compile(r"\.+$")


def normalize_text(value: object) -> object:
    """Return a display-clean version of one free-text value.

    Steps, in order:

    1. Missing values (NaN/None) stay missing.
    2. HTML entities are decoded and HTML tags removed
       (``"&lt;em&gt;ankh&lt;/em&gt;"`` -> ``"ankh"``).
    3. Unicode NFC normalization.
    4. Line breaks, tabs and repeated spaces collapse to one space; the value
       is stripped.
    5. Dangling separators at the end (``,`` ``;`` ``:``) are removed.
    6. A value that is now empty becomes missing.

    Capitalisation, internal punctuation and full stops are kept.

    Args:
        value: One cell of a text column.

    Returns:
        The cleaned string, or ``pd.NA`` if the value is missing or empty.

    Example:
        >>> normalize_text("Sealing, Amenhotep III,\\r\\n")
        'Sealing, Amenhotep III'
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return pd.NA
    text = html.unescape(str(value))
    text = _HTML_TAG_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _TRAILING_SEPARATOR_RE.sub("", text)
    return text if text else pd.NA


def text_key(value: object) -> object:
    """Return a matching key: normalized, lower-case, no trailing full stop.

    Use it to decide whether two values are "the same category"; never show
    it in reports.

    Example:
        >>> text_key("Blue Faience.")
        'blue faience'
    """
    text = normalize_text(value)
    if text is pd.NA:
        return pd.NA
    key = _TRAILING_STOP_RE.sub("", text.casefold()).strip()
    return key if key else pd.NA


def normalize_column(column: pd.Series) -> pd.Series:
    """Apply :func:`normalize_text` to a whole column (string dtype)."""
    return column.map(normalize_text).astype("string")


def text_change_summary(original: pd.Series, cleaned: pd.Series) -> dict[str, int]:
    """Describe what normalization changed in one column.

    Returns:
        A dict with the number of non-missing values, values changed,
        values that became missing, distinct values before and after, and
        distinct matching keys after (case variants merged).
    """
    before = original.dropna().astype(str)
    after = cleaned.dropna()
    changed = (original.astype("string") != cleaned).fillna(original.notna())
    return {
        "non_missing_before": int(before.size),
        "values_changed": int(changed.sum()),
        "became_missing": int((original.notna() & cleaned.isna()).sum()),
        "distinct_before": int(before.nunique()),
        "distinct_after": int(after.nunique()),
        "distinct_keys_after": int(after.map(text_key).nunique()),
    }
