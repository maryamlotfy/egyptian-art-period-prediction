"""Tests for the final model (Task 6.7)."""

import pandas as pd
import pytest

import final_model as fm
from evaluation import CLASSES, METRICS
from tuning import GRIDS


def setting_scores(means):
    """Two folds per candidate, whose mean Macro F1 is the given value."""
    return pd.DataFrame([{"candidate": number, "setting": str(number),
                          **dict.fromkeys(METRICS, mean + shift)}
                         for number, mean in enumerate(means) for shift in (-0.1, 0.1)])


def test_the_best_mean_wins_and_a_tie_goes_to_the_simpler_setting():
    assert fm.summarize_settings(setting_scores([0.3, 0.5, 0.4]))["candidate"].tolist() == [1, 2, 0]
    assert fm.summarize_settings(setting_scores([0.3, 0.5, 0.5]))["candidate"].iloc[0] == 1


def test_per_class_averages_the_splits_and_keeps_the_range():
    predictions = pd.DataFrame({
        "seed": [1, 1, 2, 2], "true": ["Roman Period"] * 4,
        "predicted": ["Roman Period", "Roman Period", "New Kingdom", "New Kingdom"]})
    table = fm.per_class_over_splits(predictions).set_index("class_label")
    assert table.index.tolist() == list(CLASSES)
    assert table.loc["Roman Period", ["f1", "f1_min", "f1_max"]].tolist() == [0.5, 0.0, 1.0]
    assert table.loc["Roman Period", "support"] == 2


def test_predictions_that_do_not_reproduce_task_6_4_are_refused(monkeypatch, tmp_path):
    pd.DataFrame({"model": ["m"] * 2, "seed": [43, 44]}).to_csv(tmp_path / "sel.csv")
    pd.DataFrame({"model": ["m"] * 2, "version": ["tuned"] * 2, "seed": [43, 44],
                  "fold": [1, 1], "macro_f1": [0.5, 0.9]}).to_csv(tmp_path / "scores.csv")
    oof = pd.DataFrame({"Object ID": [1], "fold": [1], "true": ["a"], "predicted": ["a"]})
    oof.to_csv(tmp_path / "oof_predictions_m.csv", index=False)
    monkeypatch.setattr(fm, "SEED_SELECTED_PATH", tmp_path / "sel.csv")
    monkeypatch.setattr(fm, "SEED_SCORES_PATH", tmp_path / "scores.csv")
    monkeypatch.setattr(fm, "TUNED_DIR", tmp_path)
    monkeypatch.setattr(fm, "grouped_folds", lambda train, seed: [])
    monkeypatch.setattr(fm, "Parallel", lambda n_jobs: lambda calls: [f(*a, **k)
                                                                     for f, a, k in calls])
    result = type("Result", (), {"fold_scores": pd.DataFrame({"macro_f1": [0.5]}), "oof": oof})
    monkeypatch.setattr(fm, "evaluate_tuned", lambda *args: result)
    with pytest.raises(ValueError, match="Split 44"):
        fm.tuned_predictions("m", pd.DataFrame())


def test_the_final_model_is_the_students_choice():
    assert fm.FINAL_MODEL == "rbf_svm" and fm.FINAL_MODEL in GRIDS
