"""Tests for the nested grouped tuning (Task 6.3)."""

import json

import numpy as np
import pandas as pd
import pytest

import tuning
from evaluation import METRICS, grouped_folds
from models import MODELS
from tuning import (GRIDS, N_INNER_FOLDS, compare_tuning, configured, evaluate_tuned, grid,
                    inner_folds, is_default, select_settings)


@pytest.fixture
def train():
    """60 lots of 10 records; every lot has one label (three classes)."""
    lots = np.repeat(np.arange(60), 10)
    return pd.DataFrame({"cv_group": lots.astype(str),
                         "class_label": np.array(["a", "b", "c"])[lots % 3]})


def test_grid_builds_all_combinations():
    assert grid(a=[1, 2], b=["x"]) == [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]


def test_every_real_model_has_a_grid():
    assert set(GRIDS) == set(MODELS) - {"majority_baseline"}


@pytest.mark.parametrize("name", GRIDS)
def test_grid_is_valid_and_contains_the_untuned_setting_once(name):
    for setting in GRIDS[name]:
        params = configured(name, setting).get_params()
        assert all(params[key] == value for key, value in setting.items())
    assert sum(is_default(name, setting) for setting in GRIDS[name]) == 1


def test_inner_folds_stay_in_the_outer_training_part_and_keep_lots_whole(train):
    for outer_fit, outer_test in grouped_folds(train):
        folds = inner_folds(train, outer_fit)
        assert len(folds) == N_INNER_FOLDS
        np.testing.assert_array_equal(np.sort(np.concatenate([t for _, t in folds])), outer_fit)
        outer_test_lots = set(train["cv_group"].iloc[outer_test])
        for fit, test in folds:
            fit_lots, test_lots = (set(train["cv_group"].iloc[i]) for i in (fit, test))
            assert not fit_lots & test_lots
            assert not (fit_lots | test_lots) & outer_test_lots


def inner_table(scores):
    """Inner scores of the linear SVM on one outer fold: {candidate: [score per inner fold]}."""
    return pd.DataFrame([
        {"model": "linear_svm", "outer_fold": 1, "inner_fold": inner, "candidate": candidate,
         "setting": json.dumps(GRIDS["linear_svm"][candidate]), "macro_f1": score}
        for candidate, values in scores.items() for inner, score in enumerate(values, start=1)])


def test_selection_uses_the_mean_not_the_best_single_fold():
    best = select_settings(inner_table({0: [0.9, 0.1, 0.1], 2: [0.5, 0.5, 0.5]}))
    assert best["candidate"].tolist() == [2]
    assert best["inner_macro_f1"].tolist() == [0.5]
    assert best["is_default"].tolist() == [True]


def test_tie_goes_to_the_simplest_candidate():
    best = select_settings(inner_table({3: [0.1, 0.2, 0.3], 1: [0.3, 0.2, 0.1]}))
    assert best["candidate"].tolist() == [1]


def test_each_outer_fold_gets_its_own_setting(train, monkeypatch):
    used = []
    monkeypatch.setattr(tuning, "configured", lambda name, setting, seed: setting["model__C"])
    monkeypatch.setattr(tuning, "evaluate_model",
                        lambda name, make, train, folds, describe: used.extend(make() for _ in folds))
    selected = pd.DataFrame({"model": "linear_svm", "outer_fold": [3, 1, 2, 5, 4],
                             "candidate": [2, 0, 1, 0, 3]})
    evaluate_tuned("linear_svm", selected, train, grouped_folds(train))
    assert used == [0.01, 0.1, 1.0, 10.0, 0.01]


def test_compare_tuning_pairs_the_folds():
    def scores(values):
        return pd.DataFrame({"model": "m", "fold": [1, 2], "fit_macro_f1": 0.9,
                             **{metric: values for metric in METRICS}})

    row = compare_tuning(scores([0.4, 0.6]), scores([0.5, 0.5]).iloc[::-1]).iloc[0]
    assert row["macro_f1_difference"] == 0
    assert (row["folds_better"], row["folds_worse"]) == (1, 1)
    with pytest.raises(ValueError):
        compare_tuning(scores([0.4, 0.6]).iloc[:1], scores([0.5, 0.5]))
