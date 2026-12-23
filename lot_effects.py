"""Task 7.2: do the errors describe a period, or a single accession lot?

Objects of one lot are alike, so the model tends to get them right or wrong
together. A large entry in the confusion matrix can therefore come from one
lot. This script measures that:

* for every confusion (catalogued -> predicted period): how many lots it comes
  from and the share of the largest one. A share of at least
  :data:`ONE_LOT_SHARE` marks it as "one lot", not a pattern of the period.
  The limit was set after a first look at four confusions;
* the scores if every lot had the same weight instead of every object;
* the F1 of each period without its largest lot;
* accuracy lot by lot.

Input: ``oof_details.csv`` of error_analysis.py. Output:
``outputs/interpretation/lot_*.csv``. Nothing is fitted.

Run from the project root:
    .venv/bin/python lot_effects.py
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from error_analysis import DETAILS_PATH
from evaluation import GROUP_COLUMN, ID_COLUMN, load_training_records
from fold_models import INTERPRETATION_DIR
from period_mapping import CLASSES

CONFUSION_LOTS_PATH: Path = INTERPRETATION_DIR / "lot_confusions.csv"
CLASS_LOTS_PATH: Path = INTERPRETATION_DIR / "lot_per_class.csv"
LOT_SCORES_PATH: Path = INTERPRETATION_DIR / "lot_scores.csv"

# A confusion is attributed to one lot if that lot causes at least this share.
ONE_LOT_SHARE: float = 0.5
# Confusions reported as "main": at least this share of the period's objects.
MAIN_CONFUSION_SHARE: float = 0.05

logger = logging.getLogger(__name__)


def add_lots(details: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """The predictions with each object's lot and whether they are correct."""
    lots = train.set_index(ID_COLUMN)[GROUP_COLUMN].astype(str)
    return details.assign(lot=details[ID_COLUMN].map(lots),
                          correct=details["true"] == details["predicted"])


def confusion_lots(data: pd.DataFrame) -> pd.DataFrame:
    """One row per confusion, largest share of the catalogued period first.

    ``errors`` counts predictions in all splits, so one object can count up to
    three times. ``effective_lots`` is 1 / sum(share of each lot squared): the
    number of equally large lots that would be as concentrated.
    """
    class_sizes = data["true"].value_counts()
    rows = []
    for (true, predicted), part in data[~data["correct"]].groupby(["true", "predicted"]):
        shares = part["lot"].value_counts(normalize=True)
        rows.append({"true": true, "predicted": predicted, "errors": len(part),
                     "share_of_true": len(part) / class_sizes[true], "lots": len(shares),
                     "effective_lots": 1 / (shares ** 2).sum(), "largest_lot": shares.index[0],
                     "largest_lot_share": shares.iloc[0],
                     "one_lot": shares.iloc[0] >= ONE_LOT_SHARE})
    table = pd.DataFrame(rows).sort_values("share_of_true", ascending=False, ignore_index=True)
    table.insert(4, "main", table["share_of_true"] >= MAIN_CONFUSION_SHARE)
    return table.round(4)


def class_f1(data: pd.DataFrame, lot_weights: bool = False) -> pd.Series:
    """F1 per period, mean of the splits; optionally with equal weight per lot."""
    def one_split(part: pd.DataFrame) -> pd.Series:
        weights = 1 / part.groupby("lot")["lot"].transform("size") if lot_weights else None
        return pd.Series(f1_score(part["true"], part["predicted"], labels=list(CLASSES),
                                  average=None, sample_weight=weights, zero_division=0), CLASSES)
    return pd.DataFrame([one_split(part) for _, part in data.groupby("seed")]).mean()


def per_class_lots(data: pd.DataFrame) -> pd.DataFrame:
    """Per period: its lots, its largest lot, and F1 under three ways of counting."""
    objects = data.drop_duplicates(ID_COLUMN)
    f1, f1_lots = class_f1(data), class_f1(data, lot_weights=True)
    rows = []
    for label in CLASSES:
        sizes = objects.loc[objects["true"] == label, "lot"].value_counts()
        rest = data[~((data["lot"] == sizes.index[0]) & (data["true"] == label))]
        rows.append({"class_label": label, "records": int(sizes.sum()), "lots": len(sizes),
                     "largest_lot": sizes.index[0],
                     "largest_lot_share": sizes.iloc[0] / sizes.sum(), "f1": f1[label],
                     "f1_equal_lots": f1_lots[label],
                     "f1_without_largest_lot": class_f1(rest)[label]})
    table = pd.DataFrame(rows)
    table.loc[len(table)] = {"class_label": "MACRO", "records": len(objects),
                             "lots": objects["lot"].nunique(), "f1": f1.mean(),
                             "f1_equal_lots": f1_lots.mean()}
    return table.round(4)


def lot_scores(data: pd.DataFrame) -> pd.DataFrame:
    """One row per lot, the lots with most always-wrong objects first."""
    right = data.groupby(ID_COLUMN)["correct"].transform("sum")
    grouped = data.assign(always_wrong=right == 0).groupby("lot")
    table = pd.DataFrame({
        "records": grouped[ID_COLUMN].nunique(), "periods": grouped["true"].nunique(),
        "main_period": grouped["true"].agg(lambda s: s.value_counts().index[0]),
        "main_period_share": grouped["true"].agg(lambda s: s.value_counts(normalize=True).iloc[0]),
        "main_prediction": grouped["predicted"].agg(lambda s: s.value_counts().index[0]),
        "accuracy": grouped["correct"].mean(),
        "always_wrong": grouped["always_wrong"].sum() // data["seed"].nunique()})
    table["share_of_always_wrong"] = table["always_wrong"] / table["always_wrong"].sum()
    return (table.round(4).reset_index()
            .sort_values(["always_wrong", "lot"], ascending=[False, True], ignore_index=True))


def main() -> None:
    """Write and log the three lot tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = add_lots(pd.read_csv(DETAILS_PATH), load_training_records())
    confusions, classes, lots = confusion_lots(data), per_class_lots(data), lot_scores(data)
    for table, path in ((confusions, CONFUSION_LOTS_PATH), (classes, CLASS_LOTS_PATH),
                        (lots, LOT_SCORES_PATH)):
        table.to_csv(path, index=False)
    logger.info("Main confusions:\n%s", confusions[confusions["main"]].to_string(index=False))
    logger.info("Per period:\n%s", classes.to_string(index=False))
    logger.info("Lots with most always-wrong objects:\n%s", lots.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
