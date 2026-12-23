"""Tests for Phase 7, first batch (Tasks 7.1-7.3)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC

import error_analysis as ea
import feature_importance as fi
import fold_models as fm
import lot_effects as le
import plot_interpretation as pi

NK, MK, LATE, ROMAN = "New Kingdom", "Middle Kingdom", "Late Period", "Roman Period"


@pytest.fixture(scope="module")
def svm():
    """A small fitted 4-class pipeline with overlapping classes, and its data."""
    rng = np.random.default_rng(0)
    y = np.repeat(["a", "b", "c", "d"], [60, 40, 30, 20])
    X = rng.normal(size=(150, 5)) + pd.factorize(y)[0][:, None] * 0.6
    pipeline = Pipeline([("scale", FunctionTransformer()),
                         ("model", SVC(C=10, class_weight="balanced"))]).fit(X, y)
    return pipeline, X


def details(rows):
    """Predictions from (object, split, true, predicted, lot) rows."""
    data = pd.DataFrame(rows, columns=["Object ID", "seed", "true", "predicted", "lot"])
    return data.assign(correct=data["true"] == data["predicted"])


# --- fold_models ---------------------------------------------------------

def test_changed_or_missing_predictions_are_refused():
    saved = pd.DataFrame({"Object ID": [1, 2], "predicted": ["a", "b"]})
    fm.check_predictions(pd.Series([2, 1]), np.array(["b", "a"]), saved)  # order does not matter
    with pytest.raises(ValueError):
        fm.check_predictions(pd.Series([1, 2]), np.array(["a", "a"]), saved)
    with pytest.raises(ValueError):
        fm.check_predictions(pd.Series([1]), np.array(["a"]), saved)


# --- error_analysis (7.1) ------------------------------------------------

def test_pairwise_scores_reproduce_the_svm_votes(svm):
    pipeline, X = svm
    table = ea.pairwise_scores(pipeline, X)
    wins = (table > 0).sum(axis=2)
    assert (pipeline.classes_[wins.argmax(axis=1)] == pipeline.predict(X)).all()
    assert pipeline.named_steps["model"].decision_function_shape == "ovr"  # restored


def test_margin_is_the_weakest_win_and_names_the_rival():
    table = np.array([[[np.inf, 2.0, 0.5], [-2.0, np.inf, 1.0], [-0.5, -1.0, np.inf]]])
    margin, rival = ea.margin_and_runner_up(table, np.array([0]))
    assert margin.tolist() == [0.5] and rival.tolist() == [2]


def test_consistency_counts_objects_not_predictions():
    data = details([(1, s, NK, MK, "x") for s in (1, 2, 3)]          # same wrong answer
                   + [(2, 1, NK, MK, "x"), (2, 2, NK, LATE, "x"), (2, 3, NK, MK, "x")]
                   + [(3, 1, NK, NK, "x"), (3, 2, NK, NK, "x"), (3, 3, NK, MK, "x")])
    row = ea.consistency(data).set_index("class_label").loc[NK]
    assert row[["right_in_0", "right_in_2", "wrong_same_answer"]].tolist() == [2, 1, 1]
    assert row["always_wrong_share"] == pytest.approx(2 / 3, abs=1e-4)


def test_accuracy_by_confidence_groups_and_second_choice():
    data = pd.DataFrame({"true": [NK] * 4, "predicted": [MK, MK, NK, NK],
                         "runner_up": [NK, LATE, MK, MK],
                         "confidence_rank": [0.25, 0.5, 0.75, 1.0]})
    table = ea.by_confidence(data, n_bins=2)
    assert table["accuracy"].tolist() == [0, 1, 0.5]
    assert table["true_is_runner_up"].iloc[0] == 0.5


def test_time_distance_counts_periods_apart():
    data = pd.DataFrame({"true": [NK, NK, LATE], "predicted": ["Third Intermediate Period",
                                                               "Old Kingdom", LATE]})
    row = ea.time_distance(data).set_index("class_label").loc[NK]
    assert row["errors"] == 2
    assert row["mean_distance"] == 2 and row["neighbour_share"] == 0.5  # distances 1 and 3


# --- lot_effects (7.2) ---------------------------------------------------

def test_a_confusion_from_one_lot_is_marked():
    data = details([(i, 1, LATE, MK, "big") for i in range(6)]
                   + [(10 + i, 1, LATE, MK, f"s{i}") for i in range(4)]
                   + [(20 + i, 1, LATE, NK, f"t{i}") for i in range(5)]
                   + [(30, 1, LATE, LATE, "big")])
    table = le.confusion_lots(data).set_index("predicted")
    assert bool(table.loc[MK, "one_lot"]) and table.loc[MK, "largest_lot"] == "big"
    assert table.loc[MK, "largest_lot_share"] == 0.6
    assert not table.loc[NK, "one_lot"] and table.loc[NK, "effective_lots"] == 5
    assert table.loc[MK, "share_of_true"] == pytest.approx(10 / 16)


def test_equal_lot_weights_let_a_large_lot_count_once():
    rows = [(i, 1, NK, NK, "big") for i in range(98)] + [(200, 1, NK, MK, "small")]
    f1 = le.class_f1(details(rows))[NK]
    equal = le.class_f1(details(rows), lot_weights=True)[NK]
    assert f1 > 0.99 and equal == pytest.approx(2 / 3)  # recall 1/2, precision 1


def test_lot_scores_count_always_wrong_objects_once():
    rows = [(1, s, NK, MK, "x") for s in (1, 2)] + [(2, 1, NK, NK, "x"), (2, 2, NK, MK, "x")]
    row = le.lot_scores(details(rows)).iloc[0]
    assert (row["records"], row["always_wrong"], row["accuracy"]) == (2, 1, 0.25)


# --- feature_importance (7.3) --------------------------------------------

def test_blocks_cover_groups_and_skip_a_repeated_single_block():
    names = ["A__x__1", "A__x__2", "A__y__1", "B__z__1"]
    blocks = {key: value.tolist() for key, value in fi.feature_blocks(names).items()}
    assert blocks == {("group", "A"): [0, 1, 2], ("group", "B"): [3],
                      ("block", "A__x"): [0, 1], ("block", "A__y"): [2]}


def test_shuffled_columns_move_together_and_the_rest_stays():
    X = np.arange(60).reshape(20, 3)
    shuffled = fi.shuffle_columns(X, np.array([0, 2]), np.random.default_rng(0))
    assert (shuffled[:, 1] == X[:, 1]).all() and (shuffled[:, 0] != X[:, 0]).any()
    assert (shuffled[:, 2] - shuffled[:, 0] == 2).all()


def test_fast_predict_equals_scikit_learn(svm, monkeypatch):
    pipeline, X = svm
    monkeypatch.setattr(fi, "CHUNK_SIZE", 40)  # several chunks, the last one shorter
    model = pipeline.named_steps["model"]
    assert (fi.fast_predict(model, X) == model.predict(X)).all()


def test_importance_is_clear_only_if_most_folds_and_every_split_agree():
    folds = pd.DataFrame([{"level": "group", "name": name, "seed": seed, "fold": fold,
                           "n_features": 1, "drop": -0.1 if name == "B" and seed == 3 else 0.1}
                          for name in "AB" for seed in (1, 2, 3) for fold in range(5)])
    table = fi.summarize_importance(folds).set_index("name")
    assert bool(table.loc["A", "clear"]) and not table.loc["B", "clear"]


# --- figures -------------------------------------------------------------

def test_confusion_figure_shows_main_confusions_with_their_lot():
    table = pd.DataFrame({"true": [LATE, NK], "predicted": [MK, ROMAN], "share_of_true": [.2, .01],
                          "main": [True, False], "largest_lot": ["26.10", "1"],
                          "largest_lot_share": [0.8, 0.9], "one_lot": [True, True]})
    fig = pi.plot_confusion_lots(table)
    assert [text.get_text() for text in fig.axes[0].texts] == ["80%  (lot 26.10)"]
    plt.close(fig)
