"""Tests for dates.py (Task 3.6). Examples are real catalogue dates."""

import pandas as pd
import pytest

from dates import (CLASS_DATE_RANGES, LABEL_DOUBT_ROLE, date_doubt_reason,
                   is_modern_date, year_span)


@pytest.mark.parametrize("text, expected", [
    ("ca. 1479–1425 BCE", (-1479, -1425)),
    ("ca. 300,000–90,000 B.C.", (-300000, -90000)),   # thousands separator
    ("ca. 1850–1700 B. C.", (-1850, -1700)),           # "B. C." with a space
    ("664–332 BCE", (-664, -332)),
    ("ca. 1900 B.C.", (-1900, -1900)),
    ("1st–2nd century CE", None),                      # centuries not read
    ("30 BCE–364 CE", None),                           # crosses year 0: not read
    ("", None),
])
def test_year_span(text, expected):
    assert year_span(text) == expected


def test_is_modern_date():
    assert is_modern_date("early 20th century")
    assert is_modern_date("1914–1916")
    assert not is_modern_date("ca. 1981–1975 B.C.")
    assert not is_modern_date("1st century CE")


@pytest.mark.parametrize("date, label, expected", [
    # the six records found in the training data
    ("ca. 1525–1504 B.C.", "Middle Kingdom", "outside_class"),
    ("ca. 300,000–90,000 B.C.", "Early Dynastic", "outside_class"),
    ("ca. 1295–1070 B.C.", "Middle Kingdom", "outside_class"),
    ("ca. 1981–1640 B.C. or ca. 1186–1070 B.C.", "New Kingdom", "outside_class"),
    ("early 20th century", "New Kingdom", "modern_date"),
    # consistent dates
    ("ca. 1981–1975 B.C.", "Middle Kingdom", None),
    ("ca. 1550–1300 BCE", "New Kingdom", None),
    ("ca. 1580–1300 BCE", "New Kingdom", None),          # within tolerance
    ("30 BCE–364 CE", "Roman Period", None),             # unreadable: not judged
    ("ca. 1295–1070 B.C. or later", "New Kingdom", None),
    (None, "New Kingdom", None),
    ("ca. 1295–1070 B.C.", None, None),                  # no class: not judged
])
def test_date_doubt_reason(date, label, expected):
    assert date_doubt_reason(date, label) == expected


def test_class_ranges_cover_all_classes_in_order():
    from period_mapping import CLASSES
    assert list(CLASS_DATE_RANGES) == list(CLASSES)
    for low, high in CLASS_DATE_RANGES.values():
        assert low < high


def test_add_date_checks_only_judges_training_records():
    from build_clean_dataset import add_date_checks
    data = pd.DataFrame({
        "Object Date": ["ca. 1295–1070 B.C.", "ca. 1295–1070 B.C.", "ca. 1981–1975 B.C."],
        "class_label": ["Middle Kingdom", "Middle Kingdom", "Middle Kingdom"],
        "modeling_role": ["train", "facsimile", "train"],
    })
    result, doubts = add_date_checks(data)
    assert result["modeling_role"].tolist() == [LABEL_DOUBT_ROLE, "facsimile", "train"]
    assert result["date_doubt_reason"].isna().tolist() == [False, True, True]
    assert result["class_label"].tolist() == data["class_label"].tolist()
    assert len(doubts) == 1
