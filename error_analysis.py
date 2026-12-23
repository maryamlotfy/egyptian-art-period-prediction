"""Task 7.1: which objects does the final model get wrong, and how surely?

All results use out-of-fold predictions: each object is predicted by a model
that has not seen its accession lot, once in each of the three splits.

* Consistency: is an object wrong in one split or in all three?
* Confidence: the SVM decides by comparing every pair of periods. The
  *margin* is the winning period's weakest result against any other period,
  and that other period is the *runner-up*. A large margin means that no
  other period came close. It is not a probability.
* Distance in time: how many periods lie between the catalogued and the
  predicted one? Compared with the distance expected if the wrong answers were
  spread like the model's predictions as a whole.

Input: the models of fold_models.py. Output: ``outputs/interpretation/``
(``oof_details.csv``, ``error_*.csv``).

Run from the project root:
    .venv/bin/python error_analysis.py
"""

import logging
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline

from evaluation import ID_COLUMN, TARGET_COLUMN, grouped_folds, load_training_records
from fold_models import INTERPRETATION_DIR, N_JOBS, check_predictions, load_fold_model
from final_model import OOF_PATH
from period_mapping import CLASSES
from repeat_seeds import SEEDS

DETAILS_PATH: Path = INTERPRETATION_DIR / "oof_details.csv"
CONSISTENCY_PATH: Path = INTERPRETATION_DIR / "error_consistency.csv"
CONFIDENCE_PATH: Path = INTERPRETATION_DIR / "error_by_confidence.csv"
DISTANCE_PATH: Path = INTERPRETATION_DIR / "error_time_distance.csv"

N_CONFIDENCE_BINS: int = 10

logger = logging.getLogger(__name__)


def pairwise_scores(pipeline: Pipeline, records: pd.DataFrame) -> np.ndarray:
    """The SVM's score of every period against every other one.

    Returns:
        Array ``records x classes x classes`` in the order of
        ``pipeline.classes_``; entry ``[r, i, j]`` is positive if period ``i``
        beats period ``j`` for record ``r``. The diagonal is ``inf``.
    """
    model = pipeline.named_steps["model"]
    shape = model.decision_function_shape
    model.decision_function_shape = "ovo"  # one column per pair; changes no prediction
    scores = model.decision_function(pipeline[:-1].transform(records))
    model.decision_function_shape = shape
    n_classes = len(model.classes_)
    table = np.full((len(records), n_classes, n_classes), np.inf)
    for column, (i, j) in enumerate(combinations(range(n_classes), 2)):
        table[:, i, j], table[:, j, i] = scores[:, column], -scores[:, column]
    return table


def margin_and_runner_up(table: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The predicted class's smallest pairwise score, and the class that caused it.

    Args:
        table: Output of :func:`pairwise_scores`.
        predicted: Position of the predicted class for each record.

    A negative margin is possible: the class with most wins can still lose one
    comparison.
    """
    own = table[np.arange(len(table)), predicted]
    return own.min(axis=1), own.argmin(axis=1)


def _describe_fold(seed: int, fold: int, test: pd.DataFrame, saved: pd.DataFrame) -> pd.DataFrame:
    """Predictions, margins and runners-up of one fold's test records."""
    pipeline = load_fold_model(seed, fold)
    classes = pipeline.classes_
    predicted = pipeline.predict(test)
    check_predictions(test[ID_COLUMN], predicted, saved)
    margin, runner_up = margin_and_runner_up(pairwise_scores(pipeline, test),
                                             np.searchsorted(classes, predicted))
    return pd.DataFrame({
        ID_COLUMN: test[ID_COLUMN].to_numpy(), "seed": seed, "fold": fold,
        "true": test[TARGET_COLUMN].to_numpy(), "predicted": predicted,
        "runner_up": classes[runner_up], "margin": margin.round(4),
        # Settings differ between folds, so margins are compared by rank.
        "confidence_rank": pd.Series(margin).rank(pct=True).round(4).to_numpy()})


def consistency(details: pd.DataFrame) -> pd.DataFrame:
    """Per period: in how many of the three splits are its objects right?

    ``wrong_same_answer`` counts the objects that are wrong in every split and
    get the same wrong period each time.
    """
    data = details.assign(correct=details["true"] == details["predicted"])
    objects = data.groupby(ID_COLUMN).agg(true=("true", "first"), right=("correct", "sum"),
                                          answers=("predicted", "nunique"))
    counts = objects.groupby(["true", "right"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=CLASSES, columns=range(details["seed"].nunique() + 1),
                            fill_value=0).add_prefix("right_in_")
    same = objects[(objects["right"] == 0) & (objects["answers"] == 1)].groupby("true").size()
    counts["wrong_same_answer"] = same.reindex(CLASSES, fill_value=0)
    counts.loc["ALL"] = counts.sum()
    counts["always_wrong_share"] = (
        counts["right_in_0"] / counts.filter(like="right_in_").sum(axis=1)).round(4)
    return counts.rename_axis("class_label").reset_index()


def by_confidence(details: pd.DataFrame, n_bins: int = N_CONFIDENCE_BINS) -> pd.DataFrame:
    """Accuracy per confidence group, from the least to the most confident.

    ``true_is_runner_up`` is the share of the group's *errors* whose catalogued
    period came second.
    """
    data = details.assign(
        correct=details["true"] == details["predicted"],
        second=details["true"] == details["runner_up"],
        confidence_group=np.ceil(details["confidence_rank"] * n_bins).clip(1, n_bins).astype(int))
    table = data.groupby("confidence_group").agg(predictions=("correct", "size"),
                                                 errors=("correct", lambda c: int((~c).sum())),
                                                 accuracy=("correct", "mean"))
    wrong = data[~data["correct"]]
    table["true_is_runner_up"] = wrong.groupby("confidence_group")["second"].mean()
    table.loc["ALL"] = [len(data), len(wrong), data["correct"].mean(), wrong["second"].mean()]
    return table.round(4).reset_index()


def time_distance(details: pd.DataFrame) -> pd.DataFrame:
    """Per period: how far in time are the wrong answers from the catalogued period?

    Distance 1 is the next or previous period of :data:`CLASSES`. The expected
    values assume that a wrong answer is drawn from the other periods in
    proportion to how often the model predicts them overall, so they allow for
    the model's preference for some periods.
    """
    position = {label: number for number, label in enumerate(CLASSES)}
    shares = details["predicted"].value_counts(normalize=True).reindex(CLASSES, fill_value=0)
    wrong = details[details["true"] != details["predicted"]]
    rows = []
    for label in CLASSES:
        part = wrong[wrong["true"] == label]
        distance = (part["predicted"].map(position) - position[label]).abs()
        others = shares.drop(label) / shares.drop(label).sum()
        other_distance = np.array([abs(position[other] - position[label])
                                   for other in others.index])
        rows.append({"class_label": label, "errors": len(part),
                     "mean_distance": distance.mean(),
                     "expected_distance": float((others * other_distance).sum()),
                     "neighbour_share": (distance == 1).mean(),
                     "expected_neighbour_share": float(others[other_distance == 1].sum())})
    table = pd.DataFrame(rows)
    measures = table.columns[2:]
    total = {column: np.average(table[column].fillna(0), weights=table["errors"])
             for column in measures}
    table.loc[len(table)] = {"class_label": "ALL", "errors": len(wrong), **total}
    return table.round(4)


def main() -> None:
    """Describe every out-of-fold prediction and save the error tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    saved = pd.read_csv(OOF_PATH)
    details = pd.concat(Parallel(n_jobs=N_JOBS, batch_size=1)(
        delayed(_describe_fold)(seed, fold, train.iloc[test],
                                saved[(saved["seed"] == seed) & (saved["fold"] == fold)])
        for seed in SEEDS for fold, (_, test) in enumerate(grouped_folds(train, seed), 1)),
        ignore_index=True)
    INTERPRETATION_DIR.mkdir(parents=True, exist_ok=True)
    details.to_csv(DETAILS_PATH, index=False)
    for title, table, path in (
            ("Splits in which an object is right", consistency(details), CONSISTENCY_PATH),
            ("Accuracy by confidence", by_confidence(details), CONFIDENCE_PATH),
            ("Distance in time of the errors", time_distance(details), DISTANCE_PATH)):
        table.to_csv(path, index=False)
        logger.info("%s:\n%s", title, table.to_string(index=False))


if __name__ == "__main__":
    main()
