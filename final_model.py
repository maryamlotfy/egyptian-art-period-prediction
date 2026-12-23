"""Task 6.7: settings, per-period quality and final fit of the chosen model.

The student chose the tuned RBF SVM (Option A, 2026-12-23). This script:

1. scores the model's candidate settings (``tuning.GRIDS``) on the 15 grouped
   test folds of the three splits and takes the highest mean Macro F1. These
   scores are optimistic, because the same folds choose the setting; the
   model's reported quality stays the nested score of Tasks 6.3 and 6.4;
2. predicts every record in the two extra splits with the settings tuned
   inside each fold, and checks that this gives the scores saved in Task 6.4;
3. reports precision, recall and F1 per period and the confusion matrix over
   the three splits;
4. fits the chosen setting on all training records and saves the pipeline.

Input: the outputs of tuning.py and repeat_seeds.py. Output:
``outputs/evaluation/final_*.csv``, ``final_model.json`` and the pipeline
``outputs/models/final_model.joblib`` (not in Git; rerun this script).

Run from the project root:
    .venv/bin/python final_model.py
"""

import json
import logging
import platform
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed

from compare_splits import EVALUATION_DIR
from config import RANDOM_SEED
from evaluation import (ID_COLUMN, METRICS, MODELS_DIR, TARGET_COLUMN, confusion_table,
                        grouped_folds, load_training_records, per_class_table, score_predictions)
from repeat_seeds import SEED_SCORES_PATH, SEED_SELECTED_PATH, SEED_SUMMARY_PATH, SEEDS
from tuning import GRIDS, TUNED_DIR, configured, evaluate_tuned

FINAL_MODEL: str = "rbf_svm"
N_JOBS: int = 8

SETTINGS_PATH: Path = EVALUATION_DIR / "final_setting_scores.csv"
SETTINGS_SUMMARY_PATH: Path = EVALUATION_DIR / "final_setting_summary.csv"
OOF_PATH: Path = EVALUATION_DIR / "final_oof_predictions.csv"
PER_CLASS_PATH: Path = EVALUATION_DIR / "final_per_class.csv"
CONFUSION_PATH: Path = EVALUATION_DIR / "final_confusion.csv"
DESCRIPTION_PATH: Path = EVALUATION_DIR / "final_model.json"
PIPELINE_PATH: Path = MODELS_DIR / "final_model.joblib"

logger = logging.getLogger(__name__)


def _score_setting(name: str, candidate: int, seed: int, fold: int, fit: pd.DataFrame,
                   test: pd.DataFrame) -> dict:
    """Fit one candidate setting on one fold and score its test part."""
    setting = GRIDS[name][candidate]
    pipeline = configured(name, setting, seed).fit(fit, fit[TARGET_COLUMN])
    return {"model": name, "candidate": candidate, "setting": json.dumps(setting), "seed": seed,
            "fold": fold, **score_predictions(test[TARGET_COLUMN], pipeline.predict(test))}


def score_settings(name: str, train: pd.DataFrame, seeds: Sequence[int] = SEEDS) -> pd.DataFrame:
    """Fold scores of every candidate setting of one model on every split."""
    folds = {seed: grouped_folds(train, seed) for seed in seeds}
    tasks = [(candidate, seed, fold, fit, test) for candidate in range(len(GRIDS[name]))
             for seed in seeds for fold, (fit, test) in enumerate(folds[seed], start=1)]
    rows = Parallel(n_jobs=N_JOBS, batch_size=1, verbose=1)(
        delayed(_score_setting)(name, candidate, seed, fold, train.iloc[fit], train.iloc[test])
        for candidate, seed, fold, fit, test in tasks)
    return pd.DataFrame(rows).round(6)


def summarize_settings(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean scores per candidate, best Macro F1 first; ties go to the simpler candidate.

    Candidates are numbered from the simplest to the most flexible, so on
    equal scores the lower number wins.
    """
    table = scores.groupby(["candidate", "setting"], as_index=False)[list(METRICS)].mean()
    table[list(METRICS)] = table[list(METRICS)].round(6)
    return table.sort_values(["macro_f1", "candidate"], ascending=[False, True],
                             ignore_index=True)


def tuned_predictions(name: str, train: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold predictions of the tuned model for all three splits, long format.

    The main split is read from Task 6.3. The others are predicted again
    with the settings chosen in Task 6.4.

    Raises:
        ValueError: If a repeated fold score differs from the saved one.
    """
    selected = pd.read_csv(SEED_SELECTED_PATH)
    saved = pd.read_csv(SEED_SCORES_PATH).query("model == @name and version == 'tuned'")
    results = Parallel(n_jobs=len(SEEDS) - 1)(
        delayed(evaluate_tuned)(name, selected[selected["seed"] == seed], train,
                                grouped_folds(train, seed), seed) for seed in SEEDS[1:])
    parts = [pd.read_csv(TUNED_DIR / f"oof_predictions_{name}.csv").assign(seed=RANDOM_SEED)]
    for seed, result in zip(SEEDS[1:], results):
        expected = saved.loc[saved["seed"] == seed].sort_values("fold")["macro_f1"].to_numpy()
        if not np.allclose(result.fold_scores["macro_f1"].round(4), expected, atol=1e-9):
            raise ValueError(f"Split {seed} does not reproduce the scores of Task 6.4")
        parts.append(result.oof.assign(seed=seed))
    return pd.concat(parts, ignore_index=True)[[ID_COLUMN, "seed", "fold", "true", "predicted"]]


def per_class_over_splits(predictions: pd.DataFrame) -> pd.DataFrame:
    """Precision, recall and F1 per class: mean of the splits, and the F1 range.

    Within a split the class scores use the predictions of all 5 folds
    together, so their mean is close to, but not exactly, the mean fold
    Macro F1. ``support`` is the number of records (the same in every split).
    """
    tables = pd.concat([per_class_table(part).assign(seed=seed)
                        for seed, part in predictions.groupby("seed")])
    grouped = tables.groupby("class_label", sort=False)
    result = grouped[["precision", "recall", "f1"]].mean()
    result["f1_min"], result["f1_max"] = grouped["f1"].min(), grouped["f1"].max()
    result["support"] = grouped["support"].first()
    result["n_predicted"] = grouped["n_predicted"].mean()
    return result.round(4).reset_index()


def fit_final(name: str, setting: dict, train: pd.DataFrame):
    """The chosen model fitted on all training records."""
    return configured(name, setting).fit(train, train[TARGET_COLUMN])


def describe_final(name: str, setting: dict, pipeline, train: pd.DataFrame,
                   nested: pd.Series) -> dict:
    """Facts needed to report and to reload the final model."""
    return {
        "model": name,
        "setting": setting,
        "n_training_records": len(train),
        "n_features": len(pipeline.named_steps["features"].get_feature_names_out()),
        "classes": list(pipeline.classes_),
        "reported_scores": {metric: float(nested[f"{metric}_mean"]) for metric in METRICS},
        "reported_scores_source": "nested grouped CV, mean of 15 folds in 3 splits (Task 6.4)",
        "random_seed": RANDOM_SEED,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
    }


def main() -> None:
    """Choose the setting, report the quality per period, and fit the final model."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()

    predictions = tuned_predictions(FINAL_MODEL, train)
    predictions.to_csv(OOF_PATH, index=False)
    per_class = per_class_over_splits(predictions)
    per_class.to_csv(PER_CLASS_PATH, index=False)
    confusion_table(predictions).to_csv(CONFUSION_PATH)
    logger.info("Per period, 3 splits:\n%s", per_class.to_string(index=False))

    scores = score_settings(FINAL_MODEL, train)
    scores.to_csv(SETTINGS_PATH, index=False)
    summary = summarize_settings(scores)
    summary.to_csv(SETTINGS_SUMMARY_PATH, index=False)
    logger.info("Settings (optimistic scores):\n%s", summary.to_string(index=False))

    setting = GRIDS[FINAL_MODEL][int(summary["candidate"].iloc[0])]
    pipeline = fit_final(FINAL_MODEL, setting, train)
    joblib.dump(pipeline, PIPELINE_PATH, compress=3)
    nested = (pd.read_csv(SEED_SUMMARY_PATH).query("version == 'tuned'")
              .set_index("model").loc[FINAL_MODEL])
    description = describe_final(FINAL_MODEL, setting, pipeline, train, nested)
    DESCRIPTION_PATH.write_text(json.dumps(description, indent=2) + "\n")
    logger.info("Final model:\n%s", json.dumps(description, indent=2))


if __name__ == "__main__":
    main()
