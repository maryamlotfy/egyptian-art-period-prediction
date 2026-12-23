"""Tests for the Phase 6 protocol checks (Tasks 6.1 and 6.2)."""

import numpy as np
import pandas as pd
import pytest

from compare_splits import compare, lot_overlap
from evaluation import METRICS, SUMMARY_METRICS, grouped_folds, random_folds
from label_permutation import (DESIGNS, N_PERMUTATIONS, p_value, shuffle_lots, shuffle_records,
                               single_core, summarize_permutations)
from models import MODELS


@pytest.fixture
def train():
    """60 lots of 10 records; every lot has one label (three classes)."""
    lots = np.repeat(np.arange(60), 10)
    return pd.DataFrame({"cv_group": lots.astype(str),
                         "class_label": np.array(["a", "b", "c"])[lots % 3]})


def test_random_folds_cover_every_record_once_but_split_lots(train):
    folds = random_folds(train)
    tested = np.sort(np.concatenate([test for _, test in folds]))
    np.testing.assert_array_equal(tested, np.arange(len(train)))
    assert min(lot_overlap(train, folds)) > 0.9
    assert lot_overlap(train, grouped_folds(train)) == [0.0] * 5


def test_lot_overlap_is_the_share_of_test_records_with_a_known_lot():
    train = pd.DataFrame({"cv_group": ["x", "x", "y", "z"]})
    assert lot_overlap(train, [(np.array([0]), np.array([1, 2, 3]))]) == [pytest.approx(1 / 3)]


@pytest.mark.parametrize("shuffle", [shuffle_records, shuffle_lots])
def test_shuffles_keep_class_sizes_and_change_labels(train, shuffle):
    shuffled = shuffle(train, np.random.default_rng(0))
    assert sorted(shuffled) == sorted(train["class_label"])
    assert (shuffled != train["class_label"]).mean() > 0.3
    np.testing.assert_array_equal(shuffled, shuffle(train, np.random.default_rng(0)))


def test_only_the_lot_shuffle_keeps_lots_uniform(train):
    def labels_per_lot(labels):
        return pd.Series(labels).groupby(train["cv_group"]).nunique().mean()

    # Row order must not matter: lots are found by name, not by position.
    train = train.sample(frac=1, random_state=1).reset_index(drop=True)
    assert labels_per_lot(shuffle_lots(train, np.random.default_rng(0))) == 1.0
    assert labels_per_lot(shuffle_records(train, np.random.default_rng(0))) > 2


def test_p_value_counts_the_real_score():
    assert p_value(0.5, pd.Series([0.1] * 99)) == 0.01
    assert p_value(0.5, pd.Series([0.1, 0.5, 0.9])) == 0.75


def test_summarize_permutations():
    scores = pd.DataFrame({"model": "m", "design": "d", "permutation": [1, 2, 3],
                           "macro_f1": [0.1, 0.2, 0.3], "fit_macro_f1": 0.9})
    row = summarize_permutations(scores, {("m", "d"): 0.5}).iloc[0]
    assert row["shuffled_mean"] == 0.2 and row["shuffled_max"] == 0.3
    assert row["p_value"] == 0.25 and row["n_permutations"] == 3


def test_compare_gives_random_minus_grouped():
    def scores(value):
        return pd.DataFrame({"model": "m", "fold": [1, 2], **dict.fromkeys(SUMMARY_METRICS, value)})

    table = compare(scores(0.4), scores(0.6))
    assert all(table.loc[0, f"{metric}_difference"] == pytest.approx(0.2) for metric in METRICS)
    with pytest.raises(ValueError, match="same models"):
        compare(scores(0.4), scores(0.6).assign(model="other"))


def test_permutation_settings():
    assert set(N_PERMUTATIONS) <= set(MODELS)
    assert DESIGNS["lots_random"][1] is random_folds
    assert DESIGNS["lots_grouped"][1] is DESIGNS["records_grouped"][1] is grouped_folds
    assert single_core("random_forest").named_steps["model"].n_jobs == 1
