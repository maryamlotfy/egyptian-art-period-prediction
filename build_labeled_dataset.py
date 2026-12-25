"""Phase 2, Tasks 2.5–2.6: build, validate and save the labelled dataset.

Input:  ``processed/met_egyptian_raw_subset.csv`` (all 28,159 records, unchanged)
Output: ``processed/egyptian_labeled.csv`` — the same records and original
        columns, plus the label columns listed in :data:`LABEL_COLUMNS`
        (documented in docs/DATA_DICTIONARY.md).
        ``outputs/class_distribution.csv`` — training records per class.

Every later phase starts from ``egyptian_labeled.csv``. Before saving, the
dataset is checked by :func:`validate_labeled_dataset`; if any check fails the
script stops and nothing is written.

Run from the project root:
    .venv/bin/python build_labeled_dataset.py
"""

import logging
import sys

import pandas as pd

from accession import accession_lot
from analyze_ambiguous_periods import add_label_columns
from config import OUTPUT_DIR, PROCESSED_DIR
from period_mapping import (
    CLASSES,
    LABEL_GROUPS,
    RECORD_ROLES,
    TRAINING_LABEL_GROUPS,
)

SUBSET_PATH = PROCESSED_DIR / "met_egyptian_raw_subset.csv"
LABELED_PATH = PROCESSED_DIR / "egyptian_labeled.csv"
CLASS_COUNTS_PATH = OUTPUT_DIR / "class_distribution.csv"

# Derived columns added to the original ones (see docs/DATA_DICTIONARY.md).
# Provisional analysis helpers (object_type, span_width, date_span) are left
# out on purpose: object types are rebuilt properly in Phase 3.
LABEL_COLUMNS: tuple[str, ...] = (
    "period_normalized",
    "period_corrected",
    "eras_mentioned",
    "era_start",
    "era_end",
    "n_eras",
    "mapping_status",
    "major_period",
    "parallel_culture",
    "is_uncertain",
    "has_open_bound",
    "has_alternative",
    "has_range",
    "label_group",
    "record_role",
    "class_label",
    "accession_lot",
)

# Smallest acceptable class: the Prehistoric class (156) is the smallest one
# approved in Task 2.4; anything below the planned 100-record
# threshold would mean a rule changed unexpectedly.
MIN_RECORDS_PER_CLASS = 100

logger = logging.getLogger(__name__)


def build_labeled_dataset(subset: pd.DataFrame) -> pd.DataFrame:
    """Return the original records plus the label columns.

    Args:
        subset: The Egyptian Art subset with its original 54 columns.

    Returns:
        A new DataFrame: original columns first (unchanged, same row order),
        then :data:`LABEL_COLUMNS`.
    """
    labeled = add_label_columns(subset)
    labeled["accession_lot"] = accession_lot(labeled["Object Number"])
    return labeled[list(subset.columns) + list(LABEL_COLUMNS)]


def validate_labeled_dataset(labeled: pd.DataFrame, original: pd.DataFrame) -> list[str]:
    """Check the labelled dataset; return a list of problems (empty = valid).

    Checks:
        1. Same number of records, same Object IDs in the same order.
        2. Every original column is unchanged.
        3. Label groups and record roles use only known values.
        4. Training records come only from the training label groups, and
           every training record has a class from :data:`CLASSES`.
        5. Records that are not for training have no class label.
        6. Every class is present with at least ``MIN_RECORDS_PER_CLASS``.
    """
    problems: list[str] = []

    if len(labeled) != len(original):
        problems.append(f"row count changed: {len(original)} -> {len(labeled)}")
        return problems  # later checks compare row by row
    if not labeled["Object ID"].reset_index(drop=True).equals(
        original["Object ID"].reset_index(drop=True)
    ):
        problems.append("Object IDs differ or are in a different order")

    for column in original.columns:
        if not labeled[column].reset_index(drop=True).equals(
            original[column].reset_index(drop=True)
        ):
            problems.append(f"original column changed: {column!r}")

    unknown_groups = set(labeled["label_group"]) - set(LABEL_GROUPS)
    if unknown_groups:
        problems.append(f"unknown label groups: {sorted(unknown_groups)}")
    unknown_roles = set(labeled["record_role"]) - set(RECORD_ROLES)
    if unknown_roles:
        problems.append(f"unknown record roles: {sorted(unknown_roles)}")

    train = labeled["record_role"] == "train"
    if not labeled.loc[train, "label_group"].isin(TRAINING_LABEL_GROUPS).all():
        problems.append("training records outside the training label groups")
    if not labeled.loc[train, "class_label"].isin(CLASSES).all():
        problems.append("training records without a valid class label")
    if labeled.loc[~train, "class_label"].notna().any():
        problems.append("non-training records carry a class label")

    counts = labeled.loc[train, "class_label"].value_counts()
    missing = set(CLASSES) - set(counts.index)
    if missing:
        problems.append(f"classes with no training records: {sorted(missing)}")
    too_small = counts[counts < MIN_RECORDS_PER_CLASS]
    if not too_small.empty:
        problems.append(f"classes below {MIN_RECORDS_PER_CLASS} records: {too_small.to_dict()}")

    return problems


def class_distribution(labeled: pd.DataFrame) -> pd.DataFrame:
    """Training records and percentage per class, in chronological order."""
    train = labeled[labeled["record_role"] == "train"]
    counts = train["class_label"].value_counts().reindex(CLASSES)
    table = pd.DataFrame({
        "n_records": counts,
        "pct_records": (100 * counts / counts.sum()).round(1),
        "n_lots": train.groupby("class_label")["accession_lot"].nunique().reindex(CLASSES),
    })
    table.index.name = "class_label"
    return table


def main() -> None:
    """Build, validate and save the labelled dataset."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    original = pd.read_csv(SUBSET_PATH, low_memory=False)
    labeled = build_labeled_dataset(original)

    problems = validate_labeled_dataset(labeled, original)
    if problems:
        for problem in problems:
            logger.error("Validation failed: %s", problem)
        logger.error("Nothing was saved.")
        sys.exit(1)
    logger.info("All validation checks passed (%d records, %d columns)",
                len(labeled), labeled.shape[1])

    roles = labeled["record_role"].value_counts().reindex(RECORD_ROLES)
    logger.info("Records by role:\n%s", roles.to_string())
    distribution = class_distribution(labeled)
    logger.info("Training records by class:\n%s", distribution.to_string())

    labeled.to_csv(LABELED_PATH, index=False)
    OUTPUT_DIR.mkdir(exist_ok=True)
    distribution.to_csv(CLASS_COUNTS_PATH)

    # Re-read the saved file to confirm it round-trips.
    reread = pd.read_csv(LABELED_PATH, low_memory=False)
    if len(reread) != len(labeled) or list(reread.columns) != list(labeled.columns):
        logger.error("Saved file does not match the dataset in memory")
        sys.exit(1)
    logger.info("Saved %s (%d rows) and %s",
                LABELED_PATH.relative_to(PROCESSED_DIR.parent), len(reread),
                CLASS_COUNTS_PATH.relative_to(OUTPUT_DIR.parent))


if __name__ == "__main__":
    main()
