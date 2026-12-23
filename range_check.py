"""Task 7.5: what does the model say about objects outside the training data?

* ``range_check`` (Phase 2): objects dated only roughly ("Late Period-Ptolemaic
  Period", "New Kingdom?", "Late Period or later"). Is the predicted period
  inside the catalogue's range?
* ``separate_analysis``: First Intermediate Period objects. The model does not
  know this period; are they placed next to it?
* ``facsimile``: modern painted copies of ancient walls. Does the model give
  them the period of the original?

An object is predicted only by models that have not seen its accession lot. In
each split that is the model of the fold holding the lot; if the lot is not in
the training data at all, all five models are used with weight 1/5.

A wide range is easy to hit, so every result has two baselines: the same
predictions handed out to random objects, and always New Kingdom.

Input: the models of fold_models.py. Output:
``outputs/interpretation/range_*.csv``.

Run from the project root:
    .venv/bin/python range_check.py
"""

import logging
import re
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from config import N_FOLDS
from evaluation import (CLEAN_PATH, GROUP_COLUMN, ID_COLUMN, ROLE_COLUMN, TRAIN_ROLE,
                        grouped_folds)
from fold_models import INTERPRETATION_DIR, N_JOBS, load_fold_model
from period_mapping import CLASSES, ERA_INDEX, class_label
from repeat_seeds import SEEDS

PREDICTIONS_PATH: Path = INTERPRETATION_DIR / "range_predictions.csv"
SUMMARY_PATH: Path = INTERPRETATION_DIR / "range_summary.csv"
OUTSIDE_PATH: Path = INTERPRETATION_DIR / "range_unknown_objects.csv"

RANGE_ROLE, SEPARATE_ROLE, COPY_ROLE = "range_check", "separate_analysis", "facsimile"
# Ranges with fewer objects are only part of the totals.
MIN_RANGE_OBJECTS: int = 50
MAJORITY_CLASS = "New Kingdom"

logger = logging.getLogger(__name__)


def allowed_classes(record: pd.Series) -> tuple[str, ...]:
    """The classes that agree with a roughly dated record, oldest first.

    Every class from ``era_start`` to ``era_end``; for "or later" every class
    from there on, for "or earlier" every class up to there. Eras that are not
    classes (e.g. First Intermediate Period) are left out.

    Example: "Late Period or later" gives Late, Ptolemaic and Roman Period.
    """
    first, last = ERA_INDEX[record["era_start"]], ERA_INDEX[record["era_end"]]
    if record["has_open_bound"]:
        if re.search(r"\bearlier\b", record["period_corrected"], re.IGNORECASE):
            first = 0
        else:
            last = len(ERA_INDEX) - 1
    classes = {class_label(era) for era, number in ERA_INDEX.items() if first <= number <= last}
    return tuple(label for label in CLASSES if label in classes)


def unseen_folds(lots: pd.Series, test_lots: dict[str, int]) -> pd.DataFrame:
    """Which fold models may predict each record, and with which weight.

    Args:
        lots: Lot of each record.
        test_lots: Training lot -> the fold in which it is test data.

    Returns:
        Columns ``position`` (of the record), ``fold`` and ``weight``; the
        weights of a record add up to 1.
    """
    rows = []
    for position, lot in enumerate(lots):
        folds = [test_lots[lot]] if lot in test_lots else range(1, N_FOLDS + 1)
        rows += [(position, fold, 1 / len(folds)) for fold in folds]
    return pd.DataFrame(rows, columns=["position", "fold", "weight"])


def _predict(seed: int, fold: int, records: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Predictions of one fold model for the records planned for it."""
    chosen = records.iloc[plan["position"]]
    return pd.DataFrame({ID_COLUMN: chosen[ID_COLUMN].to_numpy(), "seed": seed, "fold": fold,
                         "weight": plan["weight"].to_numpy(),
                         "predicted": load_fold_model(seed, fold).predict(chosen)})


def predict_unseen(records: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Predict every record in all three splits with models that never saw its lot."""
    lots, train_lots = records[GROUP_COLUMN].astype(str), train[GROUP_COLUMN].astype(str)
    tasks = []
    for seed in SEEDS:
        test_lots = {lot: fold for fold, (_, test) in enumerate(grouped_folds(train, seed), 1)
                     for lot in train_lots.iloc[test].unique()}
        plan = unseen_folds(lots, test_lots)
        tasks += [(seed, fold, records, part) for fold, part in plan.groupby("fold")]
    return pd.concat(Parallel(n_jobs=N_JOBS, batch_size=1)(
        delayed(_predict)(*task) for task in tasks), ignore_index=True)


def range_name(record: pd.Series) -> str:
    """A readable name of the recorded range, e.g. "Late Period to Ptolemaic Period"."""
    start, end = record["era_start"], record["era_end"]
    if record["has_open_bound"]:
        earlier = re.search(r"\bearlier\b", record["period_corrected"], re.IGNORECASE)
        return f"{start} or {'earlier' if earlier else 'later'}"
    return f"{start}, uncertain" if start == end else f"{start} to {end}"


def summarize_ranges(predictions: pd.DataFrame) -> pd.DataFrame:
    """Share of predictions inside the range, against the two baselines.

    Args:
        predictions: One row per object, split and model with ``weight``,
            ``predicted``, ``allowed`` (tuple of classes), ``range``,
            ``label_group`` and ``lot``.

    ``by_chance`` is the expected share if the model's predictions for all these
    objects were handed out to them at random.
    """
    shares = predictions.groupby("predicted")["weight"].sum() / predictions["weight"].sum()
    data = predictions.assign(
        inside=[p in a for p, a in zip(predictions["predicted"], predictions["allowed"])],
        by_chance=[shares.reindex(a, fill_value=0).sum() for a in predictions["allowed"]],
        majority=[MAJORITY_CLASS in a for a in predictions["allowed"]],
        n_allowed=predictions["allowed"].str.len())
    groups = [("ALL", "ALL", data)]
    groups += [("kind", name, part) for name, part in data.groupby("label_group")]
    sizes = data.groupby("range")[ID_COLUMN].nunique().sort_values(ascending=False)
    groups += [("range", name, data[data["range"] == name])
               for name in sizes.index[sizes >= MIN_RANGE_OBJECTS]]
    rows = []
    for level, name, part in groups:
        def mean(column: str, values: pd.DataFrame = part) -> float:
            return (values[column] * values["weight"]).sum() / values["weight"].sum()
        lots = part.drop_duplicates(ID_COLUMN)["lot"].value_counts(normalize=True)
        weighted = part["inside"] * part["weight"]
        by_lot = (weighted.groupby(part["lot"]).sum() / part.groupby("lot")["weight"].sum()).mean()
        rows.append({"level": level, "name": name, "objects": part[ID_COLUMN].nunique(),
                     "lots": len(lots), "largest_lot_share": lots.iloc[0],
                     "classes_allowed": mean("n_allowed"), "inside_range": mean("inside"),
                     "by_chance": mean("by_chance"), "always_new_kingdom": mean("majority"),
                     "inside_range_equal_lots": by_lot})
    return pd.DataFrame(rows).round(4)


def predicted_shares(predictions: pd.DataFrame) -> pd.DataFrame:
    """Weighted share of every predicted class; rows = groups of objects."""
    table = predictions.pivot_table(index="group", columns="predicted", values="weight",
                                    aggfunc="sum", fill_value=0).reindex(columns=CLASSES,
                                                                         fill_value=0)
    table = table.div(table.sum(axis=1), axis=0).round(4)
    table.insert(0, "objects", predictions.groupby("group")[ID_COLUMN].nunique())
    return table


def main() -> None:
    """Predict the three sets of objects and save the tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = pd.read_csv(CLEAN_PATH, low_memory=False)
    train = data[data[ROLE_COLUMN] == TRAIN_ROLE].reset_index(drop=True)
    records = data[data[ROLE_COLUMN].isin([RANGE_ROLE, SEPARATE_ROLE, COPY_ROLE])]
    records = records.reset_index(drop=True)
    predictions = predict_unseen(records, train)
    predictions.merge(records[[ID_COLUMN, ROLE_COLUMN]], on=ID_COLUMN).round(4).to_csv(
        PREDICTIONS_PATH, index=False)

    ranged = records[records[ROLE_COLUMN] == RANGE_ROLE]
    ranged = pd.DataFrame({
        ID_COLUMN: ranged[ID_COLUMN], "lot": ranged[GROUP_COLUMN].astype(str),
        "label_group": ranged["label_group"], "range": ranged.apply(range_name, axis=1),
        "allowed": ranged.apply(allowed_classes, axis=1)})
    possible = ranged["allowed"].str.len() > 0
    logger.info("%d objects left out: their range contains none of the 11 classes",
                (~possible).sum())
    ranged = ranged[possible]
    summary = summarize_ranges(predictions.merge(ranged, on=ID_COLUMN))
    summary.to_csv(SUMMARY_PATH, index=False)
    logger.info("Prediction inside the recorded range:\n%s", summary.to_string(index=False))

    others = records[records[ROLE_COLUMN] != RANGE_ROLE]
    group = others["class_label"].fillna("no single period").radd("Copy of: ")
    group = group.where(others[ROLE_COLUMN] == COPY_ROLE, "First Intermediate Period")
    shares = predicted_shares(predictions.merge(
        others[[ID_COLUMN]].assign(group=group), on=ID_COLUMN))
    shares.to_csv(OUTSIDE_PATH)
    logger.info("Predicted periods of the other objects:\n%s", shares.T.to_string())


if __name__ == "__main__":
    main()
