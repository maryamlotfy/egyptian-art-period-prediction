"""Tests for evaluation.py (Phase 5 evaluation harness)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from evaluation import (CLASSES, confusion_table, evaluate_model, grouped_folds,
                        per_class_table, save_fold_scores, score_predictions)

NK, MK, LP = "New Kingdom", "Middle Kingdom", "Late Period"


def _majority_pipeline() -> Pipeline:
    # The model alone: DummyClassifier ignores the columns it is given.
    return Pipeline([("model", DummyClassifier(strategy="most_frequent"))])


def _records(labels: list[str], groups: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"Object ID": range(100, 100 + len(labels)),
                         "cv_group": groups, "class_label": labels, "x": 0})


def test_score_predictions_by_hand():
    y_true = [NK, NK, NK, MK]
    y_pred = [NK, NK, NK, NK]  # always the majority class
    scores = score_predictions(y_true, y_pred)
    assert scores["accuracy"] == 0.75
    # Recall: NK 1.0, MK 0.0 (only classes present in y_true count).
    assert scores["balanced_accuracy"] == 0.5
    # F1(NK) = 2 * 0.75 * 1 / 1.75 = 6/7; the other 10 classes have F1 = 0.
    assert scores["macro_f1"] == pytest.approx((6 / 7) / len(CLASSES))


def test_baseline_learns_majority_from_fit_part_only():
    # Fit part is mostly MK, test part only NK: the prediction must be MK.
    train = _records([MK, MK, NK, NK, NK], ["a", "a", "b", "c", "c"])
    folds = [(np.array([0, 1, 2]), np.array([3, 4])),
             (np.array([3, 4]), np.array([0, 1, 2]))]
    result = evaluate_model("baseline", _majority_pipeline, train, folds)
    assert result.oof.set_index("Object ID")["predicted"].to_dict() == {
        103: MK, 104: MK, 100: NK, 101: NK, 102: NK}
    assert result.fold_scores["accuracy"].tolist() == [0.0, pytest.approx(1 / 3)]
    assert result.fold_scores["n_test"].tolist() == [2, 3]


def test_oof_has_every_record_once():
    train = _records([NK, MK, NK, LP, NK, MK], list("abcdef"))
    folds = [(np.array([0, 1, 2]), np.array([3, 4, 5])),
             (np.array([3, 4, 5]), np.array([0, 1, 2]))]
    oof = evaluate_model("baseline", _majority_pipeline, train, folds).oof
    assert sorted(oof["Object ID"]) == list(train["Object ID"])
    assert oof["true"].tolist() == [LP, NK, MK, NK, MK, NK]


@pytest.mark.parametrize("folds", [
    [(np.array([0, 1]), np.array([2, 3]))],                                  # record 0, 1 never tested
    [(np.array([0, 1]), np.array([1, 2, 3])), (np.array([2]), np.array([0, 1]))],  # record 1 twice
])
def test_evaluate_model_rejects_bad_folds(folds):
    train = _records([NK, MK, NK, LP], list("abcd"))
    with pytest.raises(ValueError):
        evaluate_model("baseline", _majority_pipeline, train, folds)


def test_grouped_folds_never_split_a_group():
    rng = np.random.default_rng(0)
    groups = [f"lot{i // 4}" for i in range(200)]  # 50 lots of 4 records
    labels = [rng.choice([NK, MK, LP]) for _ in groups]
    train = _records(labels, groups)
    folds = grouped_folds(train)
    assert len(folds) == 5
    for fit_index, test_index in folds:
        assert set(train["cv_group"].iloc[fit_index]).isdisjoint(train["cv_group"].iloc[test_index])
    assert grouped_folds(train)[0][1].tolist() == folds[0][1].tolist()  # fixed seed


def test_per_class_and_confusion_tables():
    oof = pd.DataFrame({"true": [NK, NK, MK], "predicted": [NK, NK, NK]})
    confusion = confusion_table(oof)
    assert list(confusion.index) == list(CLASSES) == list(confusion.columns)
    assert confusion.loc[NK, NK] == 2 and confusion.loc[MK, NK] == 1
    assert confusion.to_numpy().sum() == 3
    table = per_class_table(oof).set_index("class_label")
    assert table.loc[NK, "recall"] == 1.0 and table.loc[MK, "recall"] == 0.0
    assert table.loc[NK, "n_predicted"] == 3 and table["support"].sum() == 3


def test_save_fold_scores_replaces_rerun_model_and_keeps_others(tmp_path):
    def scores(model, value):
        return pd.DataFrame({"model": model, "fold": [1, 2], "macro_f1": value,
                             "balanced_accuracy": value, "accuracy": value})

    class Result:  # only .fold_scores is used
        def __init__(self, frame):
            self.fold_scores = frame

    paths = {"scores_path": tmp_path / "s.csv", "summary_path": tmp_path / "m.csv"}
    save_fold_scores([Result(scores("a", 0.1)), Result(scores("b", 0.2))], **paths)
    summary = save_fold_scores([Result(scores("a", 0.5))], **paths)
    saved = pd.read_csv(paths["scores_path"])
    assert len(saved) == 4
    assert summary.set_index("model")["macro_f1_mean"].to_dict() == {"b": 0.2, "a": 0.5}
