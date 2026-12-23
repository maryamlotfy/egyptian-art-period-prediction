"""Task 7.4: is the final model better on well documented objects?

For every kind of documentation (find place, size, excavator, Wikidata page...)
the recall of objects that have it is compared with that of objects without it.

* The comparison is made **within each period** and then averaged over the
  periods, because periods differ both in documentation and in difficulty.
* It is made twice: every object counts the same, and every accession lot
  counts the same. If the two disagree, a few large lots cause the difference.
* A third table shows which periods the model predicts for objects with and
  without a recorded find region, next to their catalogued periods.

These are associations: documented objects also differ in type and origin.
Several of the flags (Wikidata, tags, image rights) are not known to the model.

Input: ``oof_details.csv`` of error_analysis.py. Output:
``outputs/interpretation/documentation_*.csv``. Nothing is fitted.

Run from the project root:
    .venv/bin/python documentation_bias.py
"""

import logging
from pathlib import Path

import pandas as pd

from error_analysis import DETAILS_PATH
from evaluation import ID_COLUMN, load_training_records
from fold_models import INTERPRETATION_DIR
from lot_effects import add_lots
from period_mapping import CLASSES

CLASS_PATH: Path = INTERPRETATION_DIR / "documentation_per_class.csv"
SUMMARY_PATH: Path = INTERPRETATION_DIR / "documentation_summary.csv"
REGION_PATH: Path = INTERPRETATION_DIR / "documentation_region_predictions.csv"

# A period is compared if it has at least this many objects on each side.
MIN_OBJECTS: int = 20

# Flag -> column that must be filled in.
RECORDED_COLUMNS: dict[str, str] = {
    "region_recorded": "Region", "find_place_name_recorded": "Locale",
    "excavation_recorded": "Excavation", "size_recorded": "dim_max_cm",
    "has_wikidata_page": "Object Wikidata URL", "has_subject_tags": "Tags"}
# The four flags that describe how well the find and the object are recorded.
CORE_FLAGS: tuple[str, ...] = tuple(RECORDED_COLUMNS)[:4]

logger = logging.getLogger(__name__)


def documentation_flags(records: pd.DataFrame) -> pd.DataFrame:
    """One yes/no column per kind of documentation, indexed like ``records``.

    ``well_documented``: at least 3 of the 4 :data:`CORE_FLAGS`.
    ``acquired_early``: accession year up to the median of the records.
    """
    flags = pd.DataFrame({name: records[column].notna()
                          for name, column in RECORDED_COLUMNS.items()})
    flags["well_documented"] = flags[list(CORE_FLAGS)].sum(axis=1) >= 3
    flags["public_domain_image"] = records["Is Public Domain"].astype(bool)
    flags["acquired_early"] = records["AccessionYear"] <= records["AccessionYear"].median()
    return flags


def recall_by_flag(data: pd.DataFrame, flag: str) -> pd.DataFrame:
    """Recall with and without one kind of documentation, one row per period.

    Args:
        data: Predictions with ``true``, ``correct``, ``lot``, ``Object ID`` and
            the flag as a yes/no column.
    """
    objects = data.drop_duplicates(ID_COLUMN)
    rows = []
    for label in CLASSES:
        part = data[data["true"] == label]
        row = {"flag": flag, "class_label": label}
        for name, value in (("yes", True), ("no", False)):
            side = part[part[flag] == value]
            row[f"objects_{name}"] = int(((objects["true"] == label)
                                          & (objects[flag] == value)).sum())
            row[f"lots_{name}"] = side["lot"].nunique()
            row[f"recall_{name}"] = side["correct"].mean()
            row[f"lot_recall_{name}"] = side.groupby("lot")["correct"].mean().mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    table["comparable"] = (table[["objects_yes", "objects_no"]] >= MIN_OBJECTS).all(axis=1)
    table["difference"] = table["recall_yes"] - table["recall_no"]
    table["lot_difference"] = table["lot_recall_yes"] - table["lot_recall_no"]
    return table.round(4)


def summarize_flags(per_class: pd.DataFrame) -> pd.DataFrame:
    """Per flag: mean over the comparable periods, and in how many "yes" is better."""
    rows = []
    for flag, part in per_class[per_class["comparable"]].groupby("flag", sort=False):
        rows.append({"flag": flag, "periods": len(part),
                     "recall_yes": part["recall_yes"].mean(), "recall_no": part["recall_no"].mean(),
                     "difference": part["difference"].mean(),
                     "periods_yes_better": int((part["difference"] > 0).sum()),
                     "lot_difference": part["lot_difference"].mean(),
                     "periods_yes_better_lots": int((part["lot_difference"] > 0).sum())})
    return pd.DataFrame(rows).round(4)


def period_shares(data: pd.DataFrame, flag: str) -> pd.DataFrame:
    """Catalogued and predicted share of every period, with and without a flag."""
    table = pd.DataFrame(index=pd.Index(CLASSES, name="class_label"))
    for name, value in (("yes", True), ("no", False)):
        side = data[data[flag] == value]
        for kind, column in (("catalogued", "true"), ("predicted", "predicted")):
            table[f"{kind}_{name}"] = side[column].value_counts(normalize=True)
    return table.fillna(0).round(4)


def main() -> None:
    """Compare the recall for every flag and save both tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    flags = documentation_flags(train).assign(**{ID_COLUMN: train[ID_COLUMN]})
    data = add_lots(pd.read_csv(DETAILS_PATH), train)
    data = data.merge(flags, on=ID_COLUMN, validate="many_to_one")
    names = [name for name in flags if name != ID_COLUMN]
    per_class = pd.concat([recall_by_flag(data, name) for name in names], ignore_index=True)
    per_class.to_csv(CLASS_PATH, index=False)
    summary = summarize_flags(per_class)
    summary.to_csv(SUMMARY_PATH, index=False)
    logger.info("Recall with and without documentation:\n%s", summary.to_string(index=False))
    regions = period_shares(data, "region_recorded")
    regions.to_csv(REGION_PATH)
    logger.info("Periods with and without a recorded region:\n%s", regions.to_string())


if __name__ == "__main__":
    main()
