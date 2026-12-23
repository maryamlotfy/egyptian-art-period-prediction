"""Task 7.6 follow-up: do personal names left in the titles help the model?

The review of the confident errors led to a check of the title words that
become features (``features.GroupSpreadVocabulary``: at least 20 records and
5 accession lots). Three of them are names of people that the blocklist of
``title_text.py`` does not hold: "henettawy", "neferu" (often Queen Neferu)
and "senenmut". This script counts the periods of each name and fits the 15
fold models again, with the same settings, on titles without the three names.

This is a sensitivity check. The final model and its reported scores stay as
they are.

Input: the training records, ``outputs/evaluation/final_oof_predictions.csv``
and the settings of Tasks 6.3 and 6.4. Output: ``name_counts.csv``,
``name_fold_scores.csv`` and ``name_class_f1.csv`` in
``outputs/interpretation/``.

Run from the project root:
    .venv/bin/python name_check.py
"""

import logging
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from evaluation import (ID_COLUMN, TARGET_COLUMN, grouped_folds, load_training_records,
                        per_class_table, score_predictions)
from features import CV_GROUP_COLUMN, TITLE_TEXT_COLUMN
from final_model import FINAL_MODEL, OOF_PATH
from fold_models import INTERPRETATION_DIR, N_JOBS, chosen_settings
from repeat_seeds import SEEDS
from title_text import blocklist_pattern, remove_blocked
from tuning import configured

# Names among the title words that pass the vocabulary limits on all training
# records (list read by hand, 2026-12-23).
PERSONAL_NAMES: frozenset[str] = frozenset({"henettawy", "neferu", "senenmut"})

COUNTS_PATH: Path = INTERPRETATION_DIR / "name_counts.csv"
SCORES_PATH: Path = INTERPRETATION_DIR / "name_fold_scores.csv"
CLASS_PATH: Path = INTERPRETATION_DIR / "name_class_f1.csv"

logger = logging.getLogger(__name__)


def count_names(train: pd.DataFrame, names: frozenset[str] = PERSONAL_NAMES) -> pd.DataFrame:
    """Records and lots per name and period."""
    rows = []
    for name in sorted(names):
        found = train[train[TITLE_TEXT_COLUMN].str.contains(rf"\b{name}\b", na=False)]
        for period, part in found.groupby(TARGET_COLUMN):
            rows.append({"name": name, "period": period, "n_records": len(part),
                         "n_lots": part[CV_GROUP_COLUMN].nunique()})
    return pd.DataFrame(rows, columns=["name", "period", "n_records", "n_lots"])


def without_names(train: pd.DataFrame, names: frozenset[str] = PERSONAL_NAMES) -> pd.DataFrame:
    """A copy of the records with the names deleted from ``title_text``."""
    pattern = blocklist_pattern(names)
    titles = train[TITLE_TEXT_COLUMN].map(lambda text: remove_blocked(text, pattern))
    return train.assign(**{TITLE_TEXT_COLUMN: titles.astype(train[TITLE_TEXT_COLUMN].dtype)})


def _predict_fold(seed: int, fold: int, setting: dict, fit: pd.DataFrame,
                  test: pd.DataFrame) -> pd.DataFrame:
    """Fit one fold model and predict its test part (runs in a worker process)."""
    pipeline = configured(FINAL_MODEL, setting, seed).fit(fit, fit[TARGET_COLUMN])
    return pd.DataFrame({ID_COLUMN: test[ID_COLUMN].to_numpy(), "seed": seed, "fold": fold,
                         "true": test[TARGET_COLUMN].to_numpy(),
                         "predicted": pipeline.predict(test)})


def fold_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """All metrics per split and fold."""
    return pd.DataFrame([{"seed": seed, "fold": fold,
                          **score_predictions(part["true"], part["predicted"])}
                         for (seed, fold), part in predictions.groupby(["seed", "fold"])])


def class_f1(predictions: pd.DataFrame) -> pd.Series:
    """F1 per period, mean of the splits."""
    return pd.concat([per_class_table(part).set_index("class_label")["f1"]
                      for _, part in predictions.groupby("seed")], axis=1).mean(axis=1)


def main() -> None:
    """Count the names, refit without them and compare with Task 6.7."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    counts = count_names(train)
    counts.to_csv(COUNTS_PATH, index=False)
    logger.info("Names per period:\n%s", counts.to_string(index=False))

    cleaned, settings = without_names(train), chosen_settings()
    tasks = [(seed, fold, settings[seed, fold], cleaned.iloc[fit], cleaned.iloc[test])
             for seed in SEEDS for fold, (fit, test) in enumerate(grouped_folds(train, seed), 1)]
    predictions = pd.concat(Parallel(n_jobs=N_JOBS, batch_size=1)(
        delayed(_predict_fold)(*task) for task in tasks), ignore_index=True)

    saved = pd.read_csv(OOF_PATH)
    keys = ["seed", "fold"]
    scores = fold_scores(saved).merge(fold_scores(predictions), on=keys,
                                      suffixes=("_with_names", "_without_names"))
    scores.round(6).to_csv(SCORES_PATH, index=False)
    logger.info("Mean fold scores:\n%s", scores.drop(columns=keys).mean().round(4).to_string())
    difference = scores["macro_f1_without_names"] - scores["macro_f1_with_names"]
    logger.info("Macro F1 change: mean %.4f, from %.4f to %.4f, lower in %d of %d folds",
                difference.mean(), difference.min(), difference.max(),
                (difference < 0).sum(), len(difference))

    classes = pd.DataFrame({"with_names": class_f1(saved),
                            "without_names": class_f1(predictions)})
    classes["difference"] = classes["without_names"] - classes["with_names"]
    classes.round(4).to_csv(CLASS_PATH, index_label="class_label")
    logger.info("F1 per period:\n%s", classes.round(4).to_string())


if __name__ == "__main__":
    main()
