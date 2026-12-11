"""Map Met ``Period`` strings to major historical periods (Phase 2, Task 2.2).

How a Period string is mapped
-----------------------------
1. Normalize formatting (``period_text.normalize_period_text``).
2. Correct known spelling errors and expand abbreviated ranges
   (:data:`TYPO_CORRECTIONS`, :data:`ABBREVIATION_EXPANSIONS`). Every
   correction is listed here so that the change is documented.
3. Find every period *term* in the string ("Ramesside", "Saite",
   "Dynasty 30", "Naqada II", ...) and translate it to a major period
   (an *era*) using :data:`ERA_TERMS`.
4. Decide a mapping status:

   * ``single_era``: all terms point to one era. This includes ranges that
     stay inside one era ("Predynastic, Naqada I–Naqada II").
   * ``multi_era``: terms point to two or more eras ("Late Period–Ptolemaic").
   * ``modern_or_copy``: a modern object or a copy of an ancient one.
   * ``undated``: "Unknown", "Date being researched", empty.
   * ``parallel_culture``: a non-Egyptian culture that does not fit the
     Egyptian sequence (Nubian A-Group, Meroitic, Old Syrian ...).
   * ``unmapped``: none of the above; should not occur (tested).

This module only maps text to eras. Which eras become classes, and whether
uncertain or open-ended records are used for training, are separate
decisions (Tasks 2.4–2.5).
"""

import re

from period_text import normalize_period_text, period_structure_flags

# --- Era vocabulary -----------------------------------------------------------

# Major periods in chronological order. The position in this tuple is used
# to find the earliest and latest era a string mentions.
ERAS: tuple[str, ...] = (
    "Paleolithic",
    "Neolithic",
    "Predynastic",
    "Early Dynastic",
    "Old Kingdom",
    "First Intermediate Period",
    "Middle Kingdom",
    "Second Intermediate Period",
    "New Kingdom",
    "Third Intermediate Period",
    "Late Period",
    "Ptolemaic Period",
    "Roman Period",
    "Late Antique",
    "Islamic Period",
)
ERA_INDEX: dict[str, int] = {era: i for i, era in enumerate(ERAS)}

# Dynasty 25 (the Kushite kings). The Met's own records place it in the
# Third Intermediate Period: 85 records read Period "Third Intermediate
# Period" with Dynasty "Dynasty 25 (Kushite)", and the Late Period begins in
# 664 BCE with Dynasty 26 (Saite). Only 7 records follow the other
# convention ("Late Period, Kushite–Saite"). Change this to "Late Period" to
# test the alternative.
DEFAULT_KUSHITE_ERA: str = "Third Intermediate Period"

# A conventional dynasty -> era assignment. (Dynasty 11 began in the First
# Intermediate Period; it is assigned to the Middle Kingdom here.) Note: the
# Met places Dynasty 13 in the (late) Middle Kingdom, not the Second
# Intermediate Period (288 training records have Period "Middle Kingdom" with
# Dynasty 13; Task 3.6). This does not affect any label: Dynasty 13 does not
# occur in any Period string, and the Dynasty column itself is never mapped.
_DYNASTY_ERA_RANGES: tuple[tuple[int, int, str], ...] = (
    (1, 2, "Early Dynastic"),
    (3, 8, "Old Kingdom"),
    (9, 10, "First Intermediate Period"),
    (11, 12, "Middle Kingdom"),
    (13, 17, "Second Intermediate Period"),
    (18, 20, "New Kingdom"),
    (21, 24, "Third Intermediate Period"),
    (26, 31, "Late Period"),
)
_ROMAN_NUMERALS: dict[str, int] = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5}


def _term(pattern: str) -> re.Pattern:
    """Compile a whole-word, case-insensitive pattern."""
    return re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)


# (era, pattern) pairs. A string can match several of them.
ERA_TERMS: tuple[tuple[str, re.Pattern], ...] = (
    ("Paleolithic", _term(r"paleolithic")),
    ("Neolithic", _term(r"neolithic")),
    ("Predynastic", _term(r"predynastic|naqada|badarian")),
    ("Early Dynastic", _term(r"early dynastic")),
    ("Old Kingdom", _term(r"old kingdom")),
    ("First Intermediate Period", _term(r"first intermediate")),
    ("Middle Kingdom", _term(r"middle kingdom")),
    ("Second Intermediate Period", _term(r"second intermediate|hyksos")),
    ("New Kingdom", _term(r"new kingdom|ramesside|(?:post-)?amarna")),
    ("Third Intermediate Period", _term(r"third intermediate|3rd intermediate")),
    ("Late Period", _term(r"late period|late dynastic|saite|persian")),
    ("Ptolemaic Period", _term(r"ptolemaic")),
    ("Roman Period", _term(r"roman")),
    ("Late Antique", _term(r"byzantine|coptic|late antique")),
    ("Islamic Period", _term(r"islamic")),
)
_KUSHITE_RE = _term(r"kushite")
_DYNASTY_RE = re.compile(r"\bdynasty\s+(\d{1,2}|[ivx]{1,4})\b", re.IGNORECASE)

# Cultures outside the Egyptian period sequence.
PARALLEL_CULTURE_TERMS: tuple[tuple[str, re.Pattern], ...] = (
    ("Nubian", _term(r"a-group|c-group|napatan|meroitic")),
    ("Levantine", _term(r"old syrian")),
)

# --- Documented text corrections ----------------------------------------------

# (pattern, replacement, reason). Applied in order, case-insensitive.
TYPO_CORRECTIONS: tuple[tuple[str, str, str], ...] = (
    (r"\bIntermeidate\b", "Intermediate", "misspelling"),
    (r"\bIntermdiate\b", "Intermediate", "misspelling"),
    (r"\bSedcond\b", "Second", "misspelling"),
    (r"\bKingom\b", "Kingdom", "misspelling"),
    (r"\bPerod\b", "Period", "misspelling"),
    (r"\bNaqada l\b", "Naqada I", "lower-case L typed instead of Roman numeral I"),
    (r"PeriodLate\b", "Period–Late", "missing range separator"),
)

# Abbreviated ranges where the shared word is written only once.
ABBREVIATION_EXPANSIONS: dict[str, str] = {
    "Middle–New Kingdom": "Middle Kingdom–New Kingdom",
    "Second–Third Intermediate Period": (
        "Second Intermediate Period–Third Intermediate Period"
    ),
}


def correct_period_text(normalized: str) -> str:
    """Apply the documented spelling corrections and range expansions.

    Args:
        normalized: Output of ``normalize_period_text``.

    Returns:
        The corrected string (unchanged if no correction applies).

    Example:
        >>> correct_period_text("Second Intermdiate Period")
        'Second Intermediate Period'
    """
    corrected = normalized
    for pattern, replacement, _reason in TYPO_CORRECTIONS:
        corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)
    return ABBREVIATION_EXPANSIONS.get(corrected, corrected)


# --- Term detection -----------------------------------------------------------


def _dynasty_number(token: str) -> int:
    """Convert '30' or 'I' to an integer dynasty number."""
    return int(token) if token.isdigit() else _ROMAN_NUMERALS.get(token.lower(), -1)


def _era_for_dynasty(number: int, kushite_era: str) -> str | None:
    """Return the era of a dynasty number, or None if unknown."""
    if number == 25:
        return kushite_era
    for first, last, era in _DYNASTY_ERA_RANGES:
        if first <= number <= last:
            return era
    return None


def find_eras(text: str, kushite_era: str = DEFAULT_KUSHITE_ERA) -> list[str]:
    """List every era a (corrected) Period string refers to, oldest first.

    Args:
        text: A corrected Period string.
        kushite_era: Era assigned to "Kushite" and Dynasty 25.

    Returns:
        Distinct era names in chronological order; empty if none found.

    Example:
        >>> find_eras("Persian–Ptolemaic Period")
        ['Late Period', 'Ptolemaic Period']
    """
    if kushite_era not in ERA_INDEX:
        raise ValueError(f"Unknown era for Kushite: {kushite_era!r}")
    eras = {era for era, pattern in ERA_TERMS if pattern.search(text)}
    if _KUSHITE_RE.search(text):
        eras.add(kushite_era)
    for match in _DYNASTY_RE.finditer(text):
        era = _era_for_dynasty(_dynasty_number(match.group(1)), kushite_era)
        if era is not None:
            eras.add(era)
    return sorted(eras, key=ERA_INDEX.__getitem__)


def find_parallel_cultures(text: str) -> list[str]:
    """List non-Egyptian cultures named in a Period string."""
    return [name for name, pattern in PARALLEL_CULTURE_TERMS if pattern.search(text)]


# --- Mapping -------------------------------------------------------------------

LABEL_GROUPS: tuple[str, ...] = (
    "certain_single",
    "uncertain_single",
    "open_bound_single",
    "multi_era",
    "modern_or_copy",
    "parallel_culture",
    "undated",
    "unmapped",
)


# Decision (Task 2.3, approved by the student on 2026-12-10):
# only records with a certain, single-era label are used to train and
# cross-validate models. Multi-era, uncertain ("?") and open-ended ("or later")
# records are kept out of training but used as a separate range-check set:
# does the model's prediction fall inside the recorded range (or at/after the
# lower bound)? See METHODOLOGY.md, section 2.3.
TRAINING_LABEL_GROUPS: tuple[str, ...] = ("certain_single",)
RANGE_CHECK_LABEL_GROUPS: tuple[str, ...] = (
    "multi_era",
    "uncertain_single",
    "open_bound_single",
)


# Decisions (Task 2.4, approved by the student on 2026-12-10), based on the
# grouped-CV fold simulation in analyze_rare_classes.py:
# * Paleolithic (45 records, 93% from one lot) and Neolithic (111) are merged
#   into one "Prehistoric" class (156 records, 13 lots, present in every fold).
# * Late Antique (6) and Islamic Period (26, 96% from one lot) are excluded:
#   too few records and outside the main chronological scope.
# * First Intermediate Period (61; as few as 7 test records per fold) is kept
#   out of training and analysed separately: which period does the trained
#   model assign these objects to?
# * Parallel cultures (Nubian, Levantine) stay out (already not a training
#   label group).
CLASS_MERGES: dict[str, str] = {
    "Paleolithic": "Prehistoric",
    "Neolithic": "Prehistoric",
}
EXCLUDED_ERAS: tuple[str, ...] = ("Late Antique", "Islamic Period")
SEPARATE_ANALYSIS_ERAS: tuple[str, ...] = ("First Intermediate Period",)

# The final classification target, in chronological order (11 classes).
CLASSES: tuple[str, ...] = (
    "Prehistoric",
    "Predynastic",
    "Early Dynastic",
    "Old Kingdom",
    "Middle Kingdom",
    "Second Intermediate Period",
    "New Kingdom",
    "Third Intermediate Period",
    "Late Period",
    "Ptolemaic Period",
    "Roman Period",
)

# What each record is used for.
RECORD_ROLES: tuple[str, ...] = ("train", "range_check", "separate_analysis", "excluded")


def class_label(major_period: str | None) -> str | None:
    """Return the classification class of an era, or None if it has none.

    Applies :data:`CLASS_MERGES`; excluded and separately analysed eras get
    no class.

    Example:
        >>> class_label("Neolithic")
        'Prehistoric'
        >>> class_label("Islamic Period") is None
        True
    """
    if major_period is None:
        return None
    merged = CLASS_MERGES.get(major_period, major_period)
    return merged if merged in CLASSES else None


def assign_record_role(label_group: str, major_period: str | None) -> str:
    """Decide how a record is used, combining the Task 2.3 and 2.4 decisions.

    Args:
        label_group: Output of :func:`assign_label_group`.
        major_period: The record's era (None unless single era).

    Returns:
        One of :data:`RECORD_ROLES`:

        * ``train``: certain single-era label in one of :data:`CLASSES`.
        * ``range_check``: multi-era, uncertain or open-ended label.
        * ``separate_analysis``: certain First Intermediate Period records.
        * ``excluded``: copies, undated, parallel cultures, excluded eras.
    """
    if label_group in TRAINING_LABEL_GROUPS:
        if major_period in SEPARATE_ANALYSIS_ERAS:
            return "separate_analysis"
        return "train" if class_label(major_period) is not None else "excluded"
    if label_group in RANGE_CHECK_LABEL_GROUPS:
        return "range_check"
    return "excluded"


def assign_label_group(mapping: dict) -> str:
    """Split records by how trustworthy their period label is.

    Single-era records are divided by certainty, because a label like
    "Third Intermediate Period or later" names only the *earliest* possible
    period, and "Late Period ?" is a guess.

    Args:
        mapping: Output of :func:`map_period`.

    Returns:
        One of :data:`LABEL_GROUPS`. Open-ended labels take priority over
        "?" when a string has both.
    """
    status = mapping["mapping_status"]
    if status != "single_era":
        return status
    if mapping["has_open_bound"]:
        return "open_bound_single"
    if mapping["is_uncertain"]:
        return "uncertain_single"
    return "certain_single"


MAPPING_STATUSES: tuple[str, ...] = (
    "single_era",
    "multi_era",
    "modern_or_copy",
    "undated",
    "parallel_culture",
    "unmapped",
)


def map_period(raw: object, kushite_era: str = DEFAULT_KUSHITE_ERA) -> dict:
    """Map one raw Period value to its era(s) and a mapping status.

    Args:
        raw: A raw ``Period`` value (string or NaN).
        kushite_era: Era assigned to "Kushite" and Dynasty 25.

    Returns:
        A dict with:

        * ``period_normalized`` / ``period_corrected``: the text after each step.
        * ``eras_mentioned``: eras found, oldest first, joined by "; ".
        * ``era_start`` / ``era_end``: earliest and latest era (or None).
        * ``n_eras``: number of distinct eras.
        * ``mapping_status``: one of :data:`MAPPING_STATUSES`.
        * ``major_period``: the era, only when the status is ``single_era``.
        * ``parallel_culture``: e.g. "Nubian", else None.
        * ``is_uncertain``, ``has_open_bound``, ``has_alternative``,
          ``has_range``: structure flags carried over from period_text.

    Example:
        >>> map_period("New Kingdom, Ramesside")["major_period"]
        'New Kingdom'
    """
    normalized = normalize_period_text(raw)
    corrected = correct_period_text(normalized)
    flags = period_structure_flags(corrected)
    eras = find_eras(corrected, kushite_era)
    cultures = find_parallel_cultures(corrected)

    if flags["is_undated"]:
        status = "undated"
    elif flags["is_modern_or_copy"]:
        status = "modern_or_copy"
    elif len(eras) == 1:
        status = "single_era"
    elif len(eras) > 1:
        status = "multi_era"
    elif cultures:
        status = "parallel_culture"
    else:
        status = "unmapped"

    return {
        "period_normalized": normalized,
        "period_corrected": corrected,
        "eras_mentioned": "; ".join(eras),
        "era_start": eras[0] if eras else None,
        "era_end": eras[-1] if eras else None,
        "n_eras": len(eras),
        "mapping_status": status,
        "major_period": eras[0] if status == "single_era" else None,
        "parallel_culture": "; ".join(cultures) or None,
        "is_uncertain": flags["is_uncertain"],
        "has_open_bound": flags["has_open_bound"],
        "has_alternative": flags["has_alternative"],
        "has_range": flags["has_range"],
    }
