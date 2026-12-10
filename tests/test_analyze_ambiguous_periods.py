"""Tests for analyze_ambiguous_periods.py on a small hand-made table."""

import pandas as pd

from analyze_ambiguous_periods import (
    add_label_columns,
    multi_era_spans,
    provisional_object_type,
)


def make_records() -> pd.DataFrame:
    return pd.DataFrame({
        "Period": ["New Kingdom", "Late Period–Ptolemaic Period",
                   "Middle Kingdom–Early New Kingdom", "Unknown"],
        "Object Name": ["Amulet, Isis", "Statuette\r\n", "Beads; necklace", None],
        "Object Begin Date": [-1550, -664, -2030, 0],
        "Object End Date": [-1070, -30, -1500, 0],
    })


def test_provisional_object_type():
    types = provisional_object_type(make_records()["Object Name"])
    assert types.tolist() == ["amulet", "statuette", "beads", "unknown"]


def test_span_width_counts_eras_between_start_and_end():
    labeled = add_label_columns(make_records())
    # New Kingdom: single era -> 0; Late->Ptolemaic adjacent -> 1;
    # Middle Kingdom -> New Kingdom skips Second Intermediate -> 2; Unknown -> NA
    assert labeled["span_width"].tolist()[:3] == [0, 1, 2]
    assert pd.isna(labeled["span_width"].iloc[3])


def test_add_label_columns_keeps_row_order_and_count():
    records = make_records()
    labeled = add_label_columns(records)
    assert len(labeled) == len(records)
    assert labeled["label_group"].tolist() == [
        "certain_single", "multi_era", "multi_era", "undated",
    ]


def test_multi_era_spans_percentages_sum_to_100():
    spans = multi_era_spans(add_label_columns(make_records()))
    assert spans["n_records"].sum() == 2
    assert abs(spans["pct_of_multi"].sum() - 100) < 0.2
