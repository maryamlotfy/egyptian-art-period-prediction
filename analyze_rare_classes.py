"""Phase 2, Task 2.4: investigate rare classes among the training records.

For each era (and for candidate merges) this script reports:

* how many training records it has and how many accession lots they come from;
* how its records spread over the test folds of the project's evaluation
  protocol (StratifiedGroupKFold, 5 folds, grouped by accession lot,
  3 random seeds), including folds with no test records at all;
* what the objects are (object types and materials).

Only training records (``TRAINING_LABEL_GROUPS``) are analysed.

Outputs: ``outputs/rare_class_folds.csv`` (one row per class and scenario)
and ``outputs/rare_class_profiles.csv``.

Run from the project root:
    .venv/bin/python analyze_rare_classes.py
"""

import logging

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from accession import accession_lot
from analyze_ambiguous_periods import add_label_columns
from config import OUTPUT_DIR, PROCESSED_DIR
from period_mapping import CLASSES, ERA_INDEX, RECORD_ROLES, TRAINING_LABEL_GROUPS

SUBSET_PATH = PROCESSED_DIR / "met_egyptian_raw_subset.csv"

# Evaluation protocol from the Technical Plan.
N_SPLITS = 5
SEEDS: tuple[int, ...] = (0, 1, 2)

# Classes with fewer training records than this are examined in detail.
# 100 is the threshold proposed in the Technical Plan: with 5 folds it gives
# about 20 test records per fold if the records spread evenly.
RARE_CLASS_THRESHOLD = 100

# Candidate merges to compare with the unmerged classes.
SCENARIOS: dict[str, dict[str, str]] = {
    "as_mapped": {},
    "prehistoric_merged": {"Paleolithic": "Prehistoric", "Neolithic": "Prehistoric"},
}

logger = logging.getLogger(__name__)


def training_records(met: pd.DataFrame) -> pd.DataFrame:
    """Label all records and keep only those allowed for training."""
    labeled = add_label_columns(met)
    labeled["lot"] = accession_lot(labeled["Object Number"])
    return labeled[labeled["label_group"].isin(TRAINING_LABEL_GROUPS)].reset_index(drop=True)


def class_order(label: str) -> int:
    """Chronological sort key; merged labels sort with their first member."""
    if label in ERA_INDEX:
        return ERA_INDEX[label]
    if label in CLASSES:  # merged class such as "Prehistoric"
        return CLASSES.index(label) - 1
    return -1


def fold_distribution(labels: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Count each class's records in every test fold of the CV protocol.

    Args:
        labels: Class label per record.
        groups: Accession lot per record (records of a lot stay together).

    Returns:
        One row per class with ``n_records``, ``n_lots``, ``top_lot_share``,
        ``test_min``, ``test_median``, ``test_max`` (records in a test fold)
        and ``folds_with_zero`` out of ``N_SPLITS * len(SEEDS)`` folds.
    """
    per_fold = []
    for seed in SEEDS:
        splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for _, test_idx in splitter.split(labels, labels, groups):
            per_fold.append(labels.iloc[test_idx].value_counts())
    folds = pd.concat(per_fold, axis=1).fillna(0).astype(int)

    frame = pd.DataFrame({"label": labels, "lot": groups})
    summary = frame.groupby("label").agg(
        n_records=("lot", "size"),
        n_lots=("lot", "nunique"),
        top_lot_share=("lot", lambda s: s.value_counts(normalize=True).iloc[0]),
    )
    summary["test_min"] = folds.min(axis=1)
    summary["test_median"] = folds.median(axis=1)
    summary["test_max"] = folds.max(axis=1)
    summary["folds_with_zero"] = (folds == 0).sum(axis=1)
    summary["top_lot_share"] = summary["top_lot_share"].round(2)
    return summary.loc[sorted(summary.index, key=class_order)]


def class_profiles(train: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Most common object types and materials of each rare class."""
    counts = train["major_period"].value_counts()
    rare = counts[counts < RARE_CLASS_THRESHOLD].index
    rows = []
    for era in sorted(rare, key=class_order):
        subset = train[train["major_period"] == era]
        rows.append({
            "era": era,
            "n_records": len(subset),
            "top_object_types": subset["object_type"].value_counts().head(top_n).to_dict(),
            "top_media": subset["Medium"].str.lower().value_counts().head(top_n).to_dict(),
            "top_lots": subset["lot"].value_counts().head(3).to_dict(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Run the rare-class analysis under each scenario and save the tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = training_records(pd.read_csv(SUBSET_PATH, low_memory=False))
    logger.info("Training records: %d", len(train))

    tables = []
    for name, merges in SCENARIOS.items():
        labels = train["major_period"].replace(merges)
        table = fold_distribution(labels, train["lot"])
        logger.info("Scenario '%s' (%d test folds):\n%s",
                    name, N_SPLITS * len(SEEDS), table.to_string())
        tables.append(table.assign(scenario=name))

    profiles = class_profiles(train)
    logger.info("Rare-class profiles:\n%s", profiles.to_string(index=False))

    # Final target after the approved Task 2.4 decisions.
    final = train[train["record_role"] == "train"]
    final_table = fold_distribution(final["class_label"], final["lot"])
    logger.info("Final classes (%d records):\n%s", len(final), final_table.to_string())
    tables.append(final_table.assign(scenario="final_classes"))

    roles = (
        add_label_columns(pd.read_csv(SUBSET_PATH, low_memory=False))["record_role"]
        .value_counts().reindex(RECORD_ROLES, fill_value=0).rename("n_records")
    )
    logger.info("Records by role (all %d records):\n%s", int(roles.sum()), roles.to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.concat(tables).to_csv(OUTPUT_DIR / "rare_class_folds.csv", index_label="class")
    profiles.to_csv(OUTPUT_DIR / "rare_class_profiles.csv", index=False)
    roles.to_csv(OUTPUT_DIR / "record_roles.csv", index_label="record_role")
    logger.info("Saved rare_class_folds.csv, rare_class_profiles.csv, record_roles.csv")


if __name__ == "__main__":
    main()
