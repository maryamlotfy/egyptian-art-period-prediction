"""Parse the Met ``Dimensions`` text into numbers (Phase 3, Task 3.4).

Examples of the text::

    H. 11 × W. 3.8 × D. 2 cm (4 5/16 × 1 1/2 × 13/16 in.)
    h. 5 cm (1 15/16 in); w. 3 cm (1 3/16 in)
    Diam. of rim 7 cm (2 3/4 in.)
    Unframed: H. 45.3 × W. 7.8 cm (...); Framed: H. 50.5 × ... cm, 39.3 kg (...)

Approach (:func:`parse_dimensions`):

1. Pre-clean: lower-case; drop everything in brackets (the inch conversions
   and accession numbers); cut the text at "framed"/"mount" (those sizes
   describe a frame or modern mount, not the object); drop "scale 1:2"; fix
   decimal commas ("51,4" → 51.4) and thousands commas ("3,740" → 3740).
2. Read the text as a sequence of **tokens**: label (H., W., Diam. ...),
   number, unit (cm, mm, m, in, ft, g, kg, lb, oz) and range word ("to").
3. Numbers wait for their unit; when a unit arrives it applies to all
   waiting numbers ("H. 11 × W. 3.8 cm" → both in cm). Each number keeps the
   label that preceded it (or none).
4. Convert to cm (lengths) or grams (weights). For every label the **first**
   occurrence is kept: it usually describes the main object.

Missing measurements stay missing (NaN), never 0.
"""

import math
import re

import pandas as pd

# --- vocabulary -----------------------------------------------------------------

#: Output dimension → label spellings (lower-case, without the full stop).
LABELS: dict[str, tuple[str, ...]] = {
    "height": ("h", "ht", "height", "hgt"),
    "width": ("w", "width", "wd"),
    "length": ("l", "length", "lenght", "len"),
    "depth": ("d", "depth"),
    "thickness": ("th", "thick", "thickness"),
    "diameter": ("diam", "dia", "diameter"),
    "weight": ("wt", "weight"),
}
LINEAR_DIMENSIONS: tuple[str, ...] = (
    "height", "width", "length", "depth", "thickness", "diameter",
)

#: Unit → (kind, factor to cm or g, is_metric).
UNITS: dict[str, tuple[str, float, bool]] = {
    "mm": ("length", 0.1, True),
    "cm": ("length", 1.0, True),
    "m": ("length", 100.0, True),
    "in": ("length", 2.54, False),
    "ft": ("length", 30.48, False),
    "g": ("weight", 1.0, True),
    "gr": ("weight", 1.0, True),
    "kg": ("weight", 1000.0, True),
    "lb": ("weight", 453.592, False),
    "lbs": ("weight", 453.592, False),
    "oz": ("weight", 28.3495, False),
}

PARSE_STATUSES: tuple[str, ...] = (
    "parsed",          # at least one labelled dimension or a weight
    "unlabeled_only",  # sizes with a unit but no labels ("11 × 3 cm")
    "no_measurement",  # text present but no number with a unit
    "missing",         # no Dimensions text
)

_LABEL_TO_DIMENSION = {s: dim for dim, spellings in LABELS.items() for s in spellings}

# --- pre-cleaning ------------------------------------------------------------------

_BRACKETS_RE = re.compile(r"\(([^)]*)\)?")
_METRIC_UNIT_RE = re.compile(r"\d\s*(?:mm|cm|m|kg|g)\b")
_FRAME_RE = re.compile(r"\b(?:framed|frame|with mount|mount|mounted)\b")
_SCALE_RE = re.compile(r"scale\s*:?\s*\d+\s*:\s*\d+")
_SPLIT_CM_RE = re.compile(r"(?<=\d)\s*c\s+m\b")   # typo "36.8 c m"
# A text made only of numbers and separators ("6 x 5.8 x 4.3"). Such sizes
# are assumed to be in cm (student decision, Task 3.4): records of the same
# lots that do give a unit use cm with similar numbers. Anything with words
# ("see 30.8.66") is never given an assumed unit.
_UNITLESS_SIZES_RE = re.compile(r"[\d\s.,x×/\-]*\d[\d\s.,x×/\-]*")
ASSUMED_UNIT = "cm"
_DECIMAL_COMMA_RE = re.compile(r"(\d),(\d{1,2})(?!\d)")
_THOUSANDS_COMMA_RE = re.compile(r"(\d),(\d{3})(?!\d)")

# --- tokens ----------------------------------------------------------------------

_LABEL_ALTERNATIVES = "|".join(
    sorted(map(re.escape, _LABEL_TO_DIMENSION), key=len, reverse=True)
)
_TOKEN_RE = re.compile(
    rf"(?P<num>\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|(?<=\s)\.\d+)"
    rf"|(?P<unit>(?<![a-z])(?:{'|'.join(sorted(UNITS, key=len, reverse=True))})\b)"
    rf"|(?P<label>\b(?:{_LABEL_ALTERNATIVES})\b)"
    rf"|(?P<range>\bto\b|–)"
)


def _preclean(text: str) -> str:
    text = text.lower()
    # Brackets usually hold the inch conversion: drop them. A bracket holding
    # metric sizes ("16 15/16 in. (43 cm)") is kept, without the brackets.
    text = _BRACKETS_RE.sub(
        lambda m: f" ; {m.group(1)} ; " if _METRIC_UNIT_RE.search(m.group(1)) else " ", text
    )
    frame = _FRAME_RE.search(text)
    if frame:
        text = text[: frame.start()]
    text = _SCALE_RE.sub(" ", text)
    text = _SPLIT_CM_RE.sub(" cm", text)
    text = _THOUSANDS_COMMA_RE.sub(r"\1\2", text)
    text = _DECIMAL_COMMA_RE.sub(r"\1.\2", text)
    return text


def _to_number(token: str) -> float:
    """'11' -> 11.0, '3.8' -> 3.8, '15/16' -> 0.9375, '4 5/16' -> 4.3125."""
    whole, _, fraction = token.rpartition(" ") if "/" in token else ("", "", token)
    if "/" in fraction:
        numerator, denominator = fraction.split("/")
        value = float(numerator) / float(denominator) if float(denominator) else 0.0
    else:
        value = float(fraction)
    return value + (float(whole) if whole.strip() else 0.0)


def read_groups(text: str) -> list[dict]:
    """Read a pre-cleaned Dimensions text as groups of numbers sharing a unit.

    "H. 11 × W. 3.8 cm" is one group: labels [height, width], values
    [11, 3.8], unit "cm". Numbers that never receive a unit are dropped.
    A range ("L. 2 to 3 cm", "H. 7 cm to 8.5 cm") becomes its midpoint.

    Returns:
        A list of dicts with keys ``labels``, ``values`` (in the group's own
        unit) and ``unit``, in text order.
    """
    groups: list[dict] = []
    pending: list[list] = []        # [label, value] waiting for a unit
    label: str | None = None
    previous_kind = None
    range_open = False
    for match in _TOKEN_RE.finditer(text):
        kind = match.lastgroup
        token = match.group()
        if kind == "label":
            label = _LABEL_TO_DIMENSION[token]
        elif kind == "num":
            value = _to_number(token)
            if range_open and pending:
                pending[-1][1] = (pending[-1][1] + value) / 2
            else:
                pending.append([label, value])
                label = None
            range_open = False
        elif kind == "range":
            range_open = previous_kind in ("num", "unit")
            if previous_kind == "unit" and groups and not pending:
                # "H. 7 cm to 8.5 cm": reopen the last group
                last = groups.pop()
                pending = [list(pair) for pair in zip(last["labels"], last["values"])]
        elif kind == "unit":
            if pending:
                groups.append({"labels": [p[0] for p in pending],
                               "values": [p[1] for p in pending], "unit": token})
            pending = []
        previous_kind = kind
    return groups


def read_measurements(text: str) -> list[tuple[str | None, str, float]]:
    """Turn one pre-cleaned Dimensions text into converted measurements.

    Metric values are preferred: if the text has any metric group, imperial
    groups are ignored (they are conversions). When an imperial group is
    directly followed by an unlabelled metric group of the same size
    ("H. 16 15/16 in. (43 cm)"), the labels are copied to the metric group.

    Returns:
        A list of ``(dimension or None, kind, value)`` in text order, where
        kind is "length" (value in cm) or "weight" (value in g).
    """
    groups = read_groups(text)
    for current, following in zip(groups, groups[1:]):
        if (not UNITS[current["unit"]][2] and UNITS[following["unit"]][2]
                and len(current["values"]) == len(following["values"])
                and all(lab is None for lab in following["labels"])):
            following["labels"] = list(current["labels"])
    if any(UNITS[g["unit"]][2] for g in groups):
        groups = [g for g in groups if UNITS[g["unit"]][2]]
    measurements = []
    for group in groups:
        unit_kind, factor, _ = UNITS[group["unit"]]
        for label, value in zip(group["labels"], group["values"]):
            measurements.append((label, unit_kind, value * factor))
    return measurements


def parse_dimensions(value: object) -> dict:
    """Parse one Dimensions value into numeric columns.

    Returns:
        A dict with ``dim_<dimension>_cm`` for each linear dimension,
        ``weight_g``, ``dim_max_cm`` (largest linear measurement anywhere in
        the text, labelled or not), ``dim_n_measurements``,
        ``dim_has_repeated_label`` (the same dimension appears more than once,
        e.g. several parts), ``dim_unit_assumed`` (the text gave numbers
        only and cm was assumed) and ``dim_parse_status``.
    """
    result = {f"dim_{dim}_cm": math.nan for dim in LINEAR_DIMENSIONS}
    result.update({"weight_g": math.nan, "dim_max_cm": math.nan,
                   "dim_n_measurements": 0, "dim_has_repeated_label": False,
                   "dim_unit_assumed": False})
    if value is None or (not isinstance(value, str) and pd.isna(value)) or not str(value).strip():
        result["dim_parse_status"] = "missing"
        return result

    text = _preclean(str(value))
    if _UNITLESS_SIZES_RE.fullmatch(text.strip()):
        text = f"{text} {ASSUMED_UNIT}"
        result["dim_unit_assumed"] = True
    measurements = read_measurements(text)
    seen: set[str] = set()
    linear_values = []
    labelled = False
    for dimension, kind, number in measurements:
        if kind == "weight":
            if math.isnan(result["weight_g"]):
                result["weight_g"] = number
            labelled = True
            continue
        linear_values.append(number)
        if dimension is None or dimension == "weight":
            continue
        labelled = True
        if dimension in seen:
            result["dim_has_repeated_label"] = True
            continue
        seen.add(dimension)
        result[f"dim_{dimension}_cm"] = number

    result["dim_n_measurements"] = len(measurements)
    if linear_values:
        result["dim_max_cm"] = max(linear_values)
    if labelled:
        result["dim_parse_status"] = "parsed"
    elif linear_values:
        result["dim_parse_status"] = "unlabeled_only"
    else:
        result["dim_parse_status"] = "no_measurement"
    return result


def extract_dimensions(dimensions: pd.Series) -> pd.DataFrame:
    """Apply :func:`parse_dimensions` to a whole column (cached per distinct value)."""
    cache = {value: parse_dimensions(value) for value in dimensions.unique()}
    return pd.DataFrame([cache[value] for value in dimensions], index=dimensions.index)
