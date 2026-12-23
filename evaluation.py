"""Phase 5: shared evaluation harness for every classification model.

Every model of Phase 5 is evaluated in exactly the same way:

* the same training records (``modeling_role == "train"``);
* the same 5 StratifiedGroupKFold folds (target ``class_label``, groups
  ``cv_group``, seed ``config.RANDOM_SEED``), so no accession lot is ever
  split between a fold's training and test part;
* a fresh, unfitted ``Pipeline`` per fold (feature transformer + model), so
  every fitted step (category lists, vocabularies, imputation medians,
  scalers, the model) learns from the fold's training part only;
* the same metrics: Macro F1 (primary), balanced accuracy and accuracy per
  fold; precision, recall and F1 per class; and a confusion matrix, all
  computed over the 11 classes of :data:`period_mapping.CLASSES`.

Input of :func:`evaluate_model`: a function that builds an unfitted pipeline,
the training records and the folds. Output: an :class:`EvaluationResult`
with one row of scores per fold and one out-of-fold (OOF) prediction per
training record (the prediction of the fold model that did not see it).
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from config import N_FOLDS, OUTPUT_DIR, PROCESSED_DIR, RANDOM_SEED
from period_mapping import CLASSES

CLEAN_PATH: Path = PROCESSED_DIR / "egyptian_clean.csv"
MODELS_DIR: Path = OUTPUT_DIR / "models"

TARGET_COLUMN = "class_label"
GROUP_COLUMN = "cv_group"
ROLE_COLUMN = "modeling_role"
TRAIN_ROLE = "train"
ID_COLUMN = "Object ID"

FOLD_SCORES_PATH: Path = MODELS_DIR / "fold_scores.csv"
SUMMARY_PATH: Path = MODELS_DIR / "model_summary.csv"

# Per-fold metrics, in the order they are reported; the first is primary.
METRICS: tuple[str, ...] = ("macro_f1", "balanced_accuracy", "accuracy")
# Macro F1 on the fold's own training part (Task 5.2). Compared with
# ``macro_f1`` (test part) it shows how much a model memorises: a large gap
# means overfitting.
FIT_METRIC = "fit_macro_f1"
SUMMARY_METRICS: tuple[str, ...] = (*METRICS, FIT_METRIC)

# Splits other than the main one (Task 6.4, see ``random_lot_folds``): number of
# random draws, and the fewest test records a class may have in a fold. Both
# were fixed before any model was run on these splits.
LOT_DRAWS: int = 20_000
MIN_CLASS_TEST_RECORDS: int = 10

# Optional function that describes a fitted pipeline, e.g. the depth of a
# tree; its keys become extra columns of the fold scores.
Describer = Callable[[Pipeline], dict[str, float]]

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Everything one model produced on the folds.

    Attributes:
        model: The model's name.
        fold_scores: One row per fold: ``model``, ``fold``, ``n_fit``,
            ``n_test``, the :data:`METRICS`, ``fit_macro_f1``,
            ``fit_seconds`` and any columns of the model's describer.
        oof: One row per training record: ``Object ID``, ``cv_group``,
            ``fold``, ``true`` and ``predicted``.
    """

    model: str
    fold_scores: pd.DataFrame
    oof: pd.DataFrame


def load_training_records(path: Path = CLEAN_PATH) -> pd.DataFrame:
    """The training records (``modeling_role == "train"``) of the cleaned dataset."""
    data = pd.read_csv(path, low_memory=False)
    return data[data[ROLE_COLUMN] == TRAIN_ROLE].reset_index(drop=True)


def grouped_folds(train: pd.DataFrame,
                  seed: int = RANDOM_SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """The project's CV folds: whole lots (``cv_group``), balanced on ``class_label``.

    The project seed gives the main split of Phases 5 and 6, made by
    StratifiedGroupKFold. Its own seed is no use for a *different* split: it
    places the lots in order of size, so other seeds move only small lots and
    leave about 98% of the records in the same fold. Any other seed therefore
    uses :func:`random_lot_folds` (Task 6.4).

    Returns:
        ``N_FOLDS`` pairs ``(fit_index, test_index)`` of row positions.
    """
    if seed != RANDOM_SEED:
        return random_lot_folds(train, seed)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(train, train[TARGET_COLUMN], groups=train[GROUP_COLUMN]))


def random_lot_folds(train: pd.DataFrame, seed: int, n_draws: int = LOT_DRAWS,
                     min_records: int = MIN_CLASS_TEST_RECORDS,
                     ) -> list[tuple[np.ndarray, np.ndarray]]:
    """A really different grouped split: the best balanced of many random draws.

    Each draw puts every lot into a random fold. Draws in which a class has
    fewer than ``min_records`` records in any fold are rejected; of the rest,
    the draw whose folds are most alike in class shares and size is kept.
    Only labels and lot sizes are used, never a model's score.

    Raises:
        ValueError: If no draw satisfies ``min_records``.
    """
    lots, lot_of_record = np.unique(train[GROUP_COLUMN].astype(str), return_inverse=True)
    counts = pd.crosstab(lot_of_record, train[TARGET_COLUMN]).to_numpy()  # lot x class
    class_totals = counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    best_imbalance, best_folds = np.inf, None
    for _ in range(n_draws):
        fold_of_lot = rng.integers(N_FOLDS, size=len(lots))
        in_fold = np.eye(N_FOLDS)[fold_of_lot].T @ counts  # fold x class
        if in_fold.min() < min_records:
            continue
        class_shares = in_fold / class_totals
        sizes = in_fold.sum(axis=1) / len(train)
        imbalance = class_shares.std(axis=0).mean() + sizes.std()
        if imbalance < best_imbalance:
            best_imbalance, best_folds = imbalance, fold_of_lot
    if best_folds is None:
        raise ValueError(f"No draw has {min_records} records of every class in every fold")
    fold_of_record = best_folds[lot_of_record]
    return [(np.flatnonzero(fold_of_record != fold), np.flatnonzero(fold_of_record == fold))
            for fold in range(N_FOLDS)]


def random_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds that IGNORE the lots (Task 6.2, comparison only).

    Same number of folds, seed and stratification as :func:`grouped_folds`,
    but records of one accession lot may be in both the training and the
    test part. Never used to choose or report the main results.
    """
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    return list(splitter.split(train, train[TARGET_COLUMN]))


def score_predictions(y_true, y_pred) -> dict[str, float]:
    """The per-fold metrics of :data:`METRICS`.

    Macro F1 is the unweighted mean of the F1 of all 11 classes, so a class
    the model never predicts counts as F1 = 0 (``zero_division=0``).
    Balanced accuracy is the mean recall over the classes present in
    ``y_true``.

    Example: always predicting "New Kingdom" gives an accuracy equal to the
    New Kingdom share but a Macro F1 of only (F1 of New Kingdom) / 11.
    """
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=list(CLASSES), average="macro",
                             zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def evaluate_model(model: str, make_pipeline: Callable[[], Pipeline],
                   train: pd.DataFrame,
                   folds: list[tuple[np.ndarray, np.ndarray]],
                   describe: Describer | None = None) -> EvaluationResult:
    """Fit a fresh pipeline on each fold's training part and score its test part.

    Args:
        model: Name used in the result tables.
        make_pipeline: Returns a new, unfitted pipeline that takes the
            records' columns and predicts ``class_label``.
        train: Training records with ``class_label``, ``cv_group`` and
            ``Object ID`` plus the columns the pipeline reads.
        folds: ``(fit_index, test_index)`` pairs, e.g. from :func:`grouped_folds`.
        describe: Optional function of the fitted pipeline whose result
            (e.g. ``{"tree_depth": 41}``) is added to the fold's row.

    Raises:
        ValueError: If the test parts do not cover every record exactly once.
    """
    covered = np.sort(np.concatenate([test_index for _, test_index in folds]))
    if not np.array_equal(covered, np.arange(len(train))):
        raise ValueError("The test parts of the folds must cover every record exactly once")

    y = train[TARGET_COLUMN]
    score_rows, oof_parts = [], []
    for fold, (fit_index, test_index) in enumerate(folds, start=1):
        start = time.perf_counter()
        pipeline = make_pipeline().fit(train.iloc[fit_index], y.iloc[fit_index])
        fit_seconds = time.perf_counter() - start
        predicted = pipeline.predict(train.iloc[test_index])
        scores = score_predictions(y.iloc[test_index], predicted)
        fit_scores = score_predictions(y.iloc[fit_index], pipeline.predict(train.iloc[fit_index]))
        details = describe(pipeline) if describe is not None else {}
        score_rows.append({"model": model, "fold": fold, "n_fit": len(fit_index),
                           "n_test": len(test_index), **scores,
                           FIT_METRIC: fit_scores["macro_f1"],
                           "fit_seconds": round(fit_seconds, 2), **details})
        oof_parts.append(pd.DataFrame({
            ID_COLUMN: train[ID_COLUMN].iloc[test_index].to_numpy(),
            GROUP_COLUMN: train[GROUP_COLUMN].iloc[test_index].to_numpy(),
            "fold": fold,
            "true": y.iloc[test_index].to_numpy(),
            "predicted": predicted,
        }))
        logger.info("%s fold %d: macro F1 %.3f (fit part %.3f), balanced acc %.3f, "
                    "acc %.3f (%.1f s) %s", model, fold, scores["macro_f1"],
                    fit_scores["macro_f1"], scores["balanced_accuracy"], scores["accuracy"],
                    fit_seconds, details or "")
    return EvaluationResult(model, pd.DataFrame(score_rows), pd.concat(oof_parts, ignore_index=True))


def summarize(fold_scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric over the folds, one row per model."""
    summary = fold_scores.groupby("model", sort=False)[list(SUMMARY_METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def per_class_table(oof: pd.DataFrame) -> pd.DataFrame:
    """Precision, recall, F1 and support per class, from all OOF predictions."""
    precision, recall, f1, support = precision_recall_fscore_support(
        oof["true"], oof["predicted"], labels=list(CLASSES), zero_division=0)
    n_predicted = oof["predicted"].value_counts().reindex(CLASSES, fill_value=0)
    return pd.DataFrame({"class_label": CLASSES, "precision": precision, "recall": recall,
                         "f1": f1, "support": support,
                         "n_predicted": n_predicted.to_numpy()})


def confusion_table(oof: pd.DataFrame) -> pd.DataFrame:
    """Confusion matrix of the OOF predictions: rows = true class, columns = predicted."""
    matrix = confusion_matrix(oof["true"], oof["predicted"], labels=list(CLASSES))
    return pd.DataFrame(matrix, index=pd.Index(CLASSES, name="true"),
                        columns=pd.Index(CLASSES, name="predicted"))


def save_result(result: EvaluationResult, out_dir: Path = MODELS_DIR) -> None:
    """Save one model's OOF predictions, per-class table and confusion matrix.

    Files: ``oof_predictions_<model>.csv``, ``per_class_<model>.csv`` and
    ``confusion_<model>.csv`` in ``out_dir``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    result.oof.to_csv(out_dir / f"oof_predictions_{result.model}.csv", index=False)
    per_class_table(result.oof).round(4).to_csv(out_dir / f"per_class_{result.model}.csv",
                                                index=False)
    confusion_table(result.oof).to_csv(out_dir / f"confusion_{result.model}.csv")


def save_fold_scores(results: list[EvaluationResult],
                     scores_path: Path = FOLD_SCORES_PATH,
                     summary_path: Path = SUMMARY_PATH) -> pd.DataFrame:
    """Write the per-fold scores and the per-model summary; return the summary.

    Rows of models evaluated now replace their earlier rows; rows of other
    models already in the file are kept, so models can be run one at a time.
    """
    new_scores = pd.concat([result.fold_scores for result in results], ignore_index=True)
    if scores_path.is_file():
        old_scores = pd.read_csv(scores_path)
        old_scores = old_scores[~old_scores["model"].isin(new_scores["model"])]
        new_scores = pd.concat([old_scores, new_scores], ignore_index=True)
    # Round before summarizing, so that the summary is computed from exactly the
    # stored values whether a model was run now or read back from the file.
    new_scores = new_scores.round(4)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    new_scores.to_csv(scores_path, index=False)
    summary = summarize(new_scores).round(4)
    summary.to_csv(summary_path, index=False)
    return summary
