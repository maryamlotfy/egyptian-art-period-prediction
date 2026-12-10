"""Phase 3: build the cleaned dataset, one task at a time.

Input:  ``processed/egyptian_labeled.csv`` (Phase 2 output; never changed)
Output: ``processed/egyptian_clean.csv`` = every input column unchanged, plus
        new cleaned columns added by the Phase 3 tasks:

        * Task 3.1: ``<column>_clean`` for each column in :data:`TEXT_COLUMNS`.

        ``outputs/text_normalization_summary.csv``: what Task 3.1 changed.

The script stops without writing if validation fails.

Run from the project root:
    .venv/bin/python build_clean_dataset.py
"""

import logging
import sys

import pandas as pd

from build_labeled_dataset import validate_labeled_dataset
from config import OUTPUT_DIR, PROCESSED_DIR
from text_cleaning import normalize_column, text_change_summary

LABELED_PATH = PROCESSED_DIR / "egyptian_labeled.csv"
CLEAN_PATH = PROCESSED_DIR / "egyptian_clean.csv"
TEXT_SUMMARY_PATH = OUTPUT_DIR / "text_normalization_summary.csv"

# Free-text columns that later features may be built from (Phase 4 groups:
# object type, material, size, find context, acquisition, title text).
# Period, Dynasty, Reign and date columns are deliberately not cleaned here:
# they encode the target and are never features.
TEXT_COLUMNS: tuple[str, ...] = (
    "Object Name",
    "Title",
    "Medium",
    "Dimensions",
    "Credit Line",
    "Geography Type",
    "Country",
    "Region",
    "Subregion",
    "Locale",
    "Locus",
    "Excavation",
    "Tags",
)

logger = logging.getLogger(__name__)


def clean_column_name(column: str) -> str:
    """Name of the cleaned copy of a column: "Object Name" -> "object_name_clean"."""
    return column.lower().replace(" ", "_") + "_clean"


def add_normalized_text(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.1: add a normalized copy of every text column.

    Args:
        data: The labelled dataset.

    Returns:
        ``(result, summary)``: a copy of ``data`` with one ``*_clean`` column
        per :data:`TEXT_COLUMNS` entry, and a table describing the changes per
        column (see ``text_change_summary``).
    """
    result = data.copy()
    rows = {}
    for column in TEXT_COLUMNS:
        cleaned = normalize_column(data[column])
        result[clean_column_name(column)] = cleaned
        rows[column] = text_change_summary(data[column], cleaned)
    summary = pd.DataFrame.from_dict(rows, orient="index")
    summary.index.name = "column"
    return result, summary


def validate_clean_dataset(clean: pd.DataFrame, labeled: pd.DataFrame) -> list[str]:
    """Check the cleaned dataset; return a list of problems (empty = valid).

    * Every labelled-dataset column is unchanged, and the label rules still
      hold (reuses ``validate_labeled_dataset``).
    * Every expected ``*_clean`` column exists.
    * Cleaning never creates a value where the original was missing.
    """
    problems = validate_labeled_dataset(clean[labeled.columns], labeled)
    for column in TEXT_COLUMNS:
        name = clean_column_name(column)
        if name not in clean.columns:
            problems.append(f"missing cleaned column: {name}")
            continue
        invented = clean[name].notna() & labeled[column].isna()
        if invented.any():
            problems.append(f"{name}: {int(invented.sum())} values where original was missing")
    return problems


def main() -> None:
    """Build, validate and save the cleaned dataset."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    labeled = pd.read_csv(LABELED_PATH, low_memory=False)

    clean, text_summary = add_normalized_text(labeled)
    logger.info("Task 3.1 text normalization:\n%s", text_summary.to_string())

    problems = validate_clean_dataset(clean, labeled)
    if problems:
        for problem in problems:
            logger.error("Validation failed: %s", problem)
        logger.error("Nothing was saved.")
        sys.exit(1)
    logger.info("All validation checks passed (%d records, %d columns)", *clean.shape)

    clean.to_csv(CLEAN_PATH, index=False)
    OUTPUT_DIR.mkdir(exist_ok=True)
    text_summary.to_csv(TEXT_SUMMARY_PATH)
    logger.info("Saved %s and %s",
                CLEAN_PATH.relative_to(PROCESSED_DIR.parent),
                TEXT_SUMMARY_PATH.relative_to(OUTPUT_DIR.parent))


if __name__ == "__main__":
    main()
