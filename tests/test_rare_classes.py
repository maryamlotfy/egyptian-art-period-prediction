"""Tests for accession.py and the fold analysis in analyze_rare_classes.py."""

import pandas as pd

from accession import accession_lot
from analyze_rare_classes import N_SPLITS, SEEDS, fold_distribution


def test_accession_lot():
    numbers = pd.Series(["30.8.859", "10.130.1", "X.144.21", "O.C.328", "2021.41"])
    assert accession_lot(numbers).tolist() == ["30.8", "10.130", "X.144", "O.C", "2021.41"]


def test_fold_distribution_detects_a_class_trapped_in_one_lot():
    """A class whose records all share one lot appears in only one test fold
    per seed, so it has zero test records in the other folds."""
    labels = pd.Series(["common"] * 100 + ["rare"] * 10)
    lots = pd.Series([f"lot{i % 20}" for i in range(100)] + ["single_lot"] * 10)
    table = fold_distribution(labels, lots)
    assert table.loc["rare", "n_lots"] == 1
    assert table.loc["rare", "top_lot_share"] == 1.0
    assert table.loc["rare", "folds_with_zero"] == (N_SPLITS - 1) * len(SEEDS)
    assert table.loc["rare", "test_max"] == 10


def test_fold_distribution_counts_every_record_once_per_seed():
    labels = pd.Series(["a"] * 50 + ["b"] * 50)
    lots = pd.Series([f"lot{i}" for i in range(100)])
    table = fold_distribution(labels, lots)
    assert table["n_records"].sum() == 100
    assert (table["test_min"] >= 0).all()
