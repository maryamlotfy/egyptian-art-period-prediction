"""Unit tests for period_mapping.py, using real Period strings from the Met data."""

import pytest

from period_mapping import (
    ERAS,
    correct_period_text,
    find_eras,
    map_period,
)

# --- Corrections ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Second Intermdiate Period", "Second Intermediate Period"),
        ("Third Intermeidate–Late Period", "Third Intermediate–Late Period"),
        ("Middle Kingdom–Sedcond Intermediate Period",
         "Middle Kingdom–Second Intermediate Period"),
        ("Original: New Kingom", "Original: New Kingdom"),
        ("Late Perod–Ptolemaic Period", "Late Period–Ptolemaic Period"),
        ("Predynastic, Late Naqada l–Naqada II", "Predynastic, Late Naqada I–Naqada II"),
        ("Third Intermediate PeriodLate Period", "Third Intermediate Period–Late Period"),
        ("Middle–New Kingdom", "Middle Kingdom–New Kingdom"),
        # Correct strings are left untouched
        ("New Kingdom, Ramesside", "New Kingdom, Ramesside"),
        # "Naqada II" must not be damaged by the "Naqada l" rule
        ("Predynastic, Naqada II", "Predynastic, Naqada II"),
    ],
)
def test_correct_period_text(text, expected):
    assert correct_period_text(text) == expected


# --- Single-era strings (including ranges inside one era) ------------------------


@pytest.mark.parametrize(
    "raw, era",
    [
        ("New Kingdom", "New Kingdom"),
        ("New KIngdom", "New Kingdom"),  # case typo
        ("New Kingdom, Ramesside", "New Kingdom"),
        ("Ramesside Period", "New Kingdom"),
        ("New Kingdom, post-Amarna Period", "New Kingdom"),
        ("Late Period, Saite", "Late Period"),
        ("Saite Period", "Late Period"),
        ("First Persian Period", "Late Period"),
        ("Late Naqada II", "Predynastic"),
        ("Predynastic, Naqada I–Naqada II", "Predynastic"),  # range within one era
        ("Predynastic, Badarian", "Predynastic"),
        ("Second Intermediate Period, Hyksos", "Second Intermediate Period"),
        ("Second Intermdiate Period", "Second Intermediate Period"),  # typo
        ("Middle Kingdom, Dynasty 12", "Middle Kingdom"),
        ("New Kingdom to 3rd Intermediate Period", None),  # multi: checked below
        ("Third Intermediate Period (Kushite)", "Third Intermediate Period"),
        ("Third Intermediate Period–Kushite Period", "Third Intermediate Period"),
        ("Roman Period, Claudian or early Flavian", "Roman Period"),
        ("Neolithic Period, Buto–Merimda–Maadi", "Neolithic"),
        ("Lower Paleolithic Period", "Paleolithic"),
        ("Coptic Period", "Late Antique"),
        ("Islamic Period", "Islamic Period"),
        ("Late Period ?", "Late Period"),  # uncertain, but one era
        ("Roman Period or later", "Roman Period"),  # open bound, but one era
    ],
)
def test_single_era(raw, era):
    result = map_period(raw)
    if era is None:
        assert result["mapping_status"] == "multi_era"
    else:
        assert result["mapping_status"] == "single_era"
        assert result["major_period"] == era


# --- Multi-era strings: the cases the old substring rule got wrong ----------------


@pytest.mark.parametrize(
    "raw, start, end",
    [
        ("Late Period–Ptolemaic Period", "Late Period", "Ptolemaic Period"),
        ("Persian-Ptolemaic Period", "Late Period", "Ptolemaic Period"),
        ("Middle-New Kingdom", "Middle Kingdom", "New Kingdom"),
        ("Second–Third Intermediate Period",
         "Second Intermediate Period", "Third Intermediate Period"),
        ("Neolithic–Predynastic Period", "Neolithic", "Predynastic"),
        ("Predynastic, Naqada III–Dynasty 1", "Predynastic", "Early Dynastic"),
        ("Predynastic Period-Dynasty I", "Predynastic", "Early Dynastic"),
        ("Dynasty 30–Ptolemaic Period", "Late Period", "Ptolemaic Period"),
        ("Late Dynastic - Ptolemaic Period", "Late Period", "Ptolemaic Period"),
        ("Ramesside–Third Intermediate Period", "New Kingdom", "Third Intermediate Period"),
        ("Second Intermediate Period–early Dynasty 18",
         "Second Intermediate Period", "New Kingdom"),
        ("Ptolemaic or Roman Period", "Ptolemaic Period", "Roman Period"),
        ("Roman Period and Islamic Period", "Roman Period", "Islamic Period"),
        ("Third Intermediate PeriodLate Period",
         "Third Intermediate Period", "Late Period"),
        ("Middle Kingdom–Early New Kingdom; reused Third Intermediate Period",
         "Middle Kingdom", "Third Intermediate Period"),
    ],
)
def test_multi_era(raw, start, end):
    result = map_period(raw)
    assert result["mapping_status"] == "multi_era"
    assert result["major_period"] is None
    assert (result["era_start"], result["era_end"]) == (start, end)


# --- Other statuses ----------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, status",
    [
        ("Twentieth Century; original New Kingdom", "modern_or_copy"),
        ("Original: New Kingom", "modern_or_copy"),
        ("Modern (model); Old Kingdom (original)", "modern_or_copy"),
        ("Unknown", "undated"),
        ("Dates being researched", "undated"),
        (None, "undated"),
        ("Meroitic Period", "parallel_culture"),
        ("A-Group", "parallel_culture"),
        ("Old Syrian Period", "parallel_culture"),
    ],
)
def test_other_statuses(raw, status):
    result = map_period(raw)
    assert result["mapping_status"] == status
    assert result["major_period"] is None


def test_copy_keeps_the_era_of_the_original():
    """A facsimile is excluded from labels, but we still record what it copies."""
    result = map_period("Twentieth Century; original New Kingdom")
    assert result["eras_mentioned"] == "New Kingdom"


# --- The Kushite setting ------------------------------------------------------------


def test_kushite_setting_changes_the_mapping():
    text = "Third Intermediate Period (Kushite)"
    assert map_period(text)["mapping_status"] == "single_era"
    alternative = map_period(text, kushite_era="Late Period")
    assert alternative["mapping_status"] == "multi_era"


def test_unknown_kushite_era_is_rejected():
    with pytest.raises(ValueError):
        find_eras("Kushite", kushite_era="Kushite Period")


def test_eras_are_returned_in_chronological_order():
    eras = find_eras("Ptolemaic Period–Late Period")  # written in reverse
    assert eras == ["Late Period", "Ptolemaic Period"]
    assert eras == sorted(eras, key=ERAS.index)


# --- Label groups (Task 2.3) ----------------------------------------------------

from period_mapping import assign_label_group  # noqa: E402


@pytest.mark.parametrize(
    "raw, group",
    [
        ("New Kingdom, Ramesside", "certain_single"),
        ("Late Period ?", "uncertain_single"),
        ("Probably Late Period", "uncertain_single"),
        ("Third Intermediate Period or later", "open_bound_single"),
        ("New Kingdom or later ?", "open_bound_single"),  # open bound wins over "?"
        ("Late Period–Ptolemaic Period", "multi_era"),
        ("Original: New Kingdom", "modern_or_copy"),
        ("Meroitic Period", "parallel_culture"),
        ("Unknown", "undated"),
    ],
)
def test_assign_label_group(raw, group):
    assert assign_label_group(map_period(raw)) == group


def test_training_and_range_check_groups_do_not_overlap():
    """A record must never be both a training record and a range-check record."""
    from period_mapping import (
        LABEL_GROUPS, RANGE_CHECK_LABEL_GROUPS, TRAINING_LABEL_GROUPS,
    )
    assert not set(TRAINING_LABEL_GROUPS) & set(RANGE_CHECK_LABEL_GROUPS)
    assert set(TRAINING_LABEL_GROUPS) | set(RANGE_CHECK_LABEL_GROUPS) <= set(LABEL_GROUPS)


# --- Class decisions (Task 2.4) ---------------------------------------------------

from period_mapping import (  # noqa: E402
    CLASS_MERGES, CLASSES, EXCLUDED_ERAS, SEPARATE_ANALYSIS_ERAS,
    assign_record_role, class_label,
)


def test_every_era_has_exactly_one_fate():
    """Each era must become a class, be excluded, or be analysed separately."""
    for era in ERAS:
        fates = [
            class_label(era) is not None,
            era in EXCLUDED_ERAS,
            era in SEPARATE_ANALYSIS_ERAS,
        ]
        assert sum(fates) == 1, era


def test_classes_are_in_chronological_order():
    first_era = [next(e for e in ERAS if class_label(e) == c) for c in CLASSES]
    assert first_era == sorted(first_era, key=ERAS.index)


@pytest.mark.parametrize(
    "raw, role, cls",
    [
        ("New Kingdom, Ramesside", "train", "New Kingdom"),
        ("Neolithic Period", "train", "Prehistoric"),
        ("Lower Paleolithic Period", "train", "Prehistoric"),
        ("First Intermediate Period", "separate_analysis", None),
        ("Islamic Period", "excluded", None),
        ("Coptic Period", "excluded", None),
        ("Meroitic Period", "excluded", None),
        ("Original: New Kingdom", "excluded", None),
        ("Late Period–Ptolemaic Period", "range_check", None),
        ("Third Intermediate Period or later", "range_check", None),
        ("First Intermediate Period?", "range_check", None),
    ],
)
def test_record_roles(raw, role, cls):
    mapping = map_period(raw)
    result_role = assign_record_role(assign_label_group(mapping), mapping["major_period"])
    assert result_role == role
    if role == "train":
        assert class_label(mapping["major_period"]) == cls


def test_merges_only_point_to_real_classes():
    assert set(CLASS_MERGES.values()) <= set(CLASSES)
