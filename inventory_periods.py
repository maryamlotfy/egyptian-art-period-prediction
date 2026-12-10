"""Phase 2, Task 2.1: inventory every distinct value of the Period field.

Reads the Egyptian Art subset (read-only), normalizes each Period string,
describes its structure, and saves one row per distinct normalized string to
``outputs/period_inventory.csv``. This table is the evidence base for the
period-mapping rules written in Task 2.2.

Run from the project root:
    .venv/bin/python inventory_periods.py
"""

import logging

import pandas as pd

from config import OUTPUT_DIR, PROCESSED_DIR
from period_text import (
    STRUCTURE_CATEGORIES,
    normalize_period_text,
    period_structure_flags,
    primary_structure_category,
)

SUBSET_PATH = PROCESSED_DIR / "met_egyptian_raw_subset.csv"
INVENTORY_PATH = OUTPUT_DIR / "period_inventory.csv"

# The 13 names searched for by the first-pass rule in explore2.py.
LEGACY_PERIOD_NAMES: tuple[str, ...] = (
    "Predynastic", "Early Dynastic", "Old Kingdom", "First Intermediate",
    "Middle Kingdom", "Second Intermediate", "New Kingdom",
    "Third Intermediate", "Late Period", "Ptolemaic", "Roman",
    "Coptic", "Byzantine",
)

logger = logging.getLogger(__name__)


def legacy_first_pass_label(text: str) -> str:
    """Reproduce explore2.py's ``major_period`` rule, for comparison only.

    explore2.py runs all its analyses on import, so the rule is restated here
    rather than imported. It will be replaced by the Task 2.2 mapping.

    Args:
        text: A Period string.

    Returns:
        The single matching period name, "Multi-period" or "Unmatched".
    """
    found = [name for name in LEGACY_PERIOD_NAMES if name.lower() in text.lower()]
    if len(found) == 1:
        return found[0]
    return "Multi-period" if found else "Unmatched"


def build_period_inventory(period: pd.Series) -> pd.DataFrame:
    """Build one row per distinct normalized Period string.

    Args:
        period: The raw ``Period`` column (one value per object record).

    Returns:
        A DataFrame sorted by record count, with columns:
        ``period_normalized``, ``n_records``, ``n_raw_variants`` (how many
        different raw spellings collapsed into this string), ``raw_examples``,
        one boolean column per structure flag, ``structure_category`` and
        ``legacy_first_pass``.
    """
    records = pd.DataFrame(
        {"period_raw": period, "period_normalized": period.map(normalize_period_text)}
    )
    inventory = (
        records.groupby("period_normalized", dropna=False)
        .agg(
            n_records=("period_raw", "size"),
            n_raw_variants=("period_raw", "nunique"),
            raw_examples=("period_raw", lambda s: " | ".join(map(repr, s.dropna().unique()[:3]))),
        )
        .reset_index()
    )
    flags = inventory["period_normalized"].map(period_structure_flags).apply(pd.Series)
    inventory = pd.concat([inventory, flags], axis=1)
    inventory["structure_category"] = flags.apply(
        lambda row: primary_structure_category(row.to_dict()), axis=1
    )
    inventory["legacy_first_pass"] = inventory["period_normalized"].map(
        legacy_first_pass_label
    )
    return inventory.sort_values(
        ["n_records", "period_normalized"], ascending=[False, True]
    ).reset_index(drop=True)


def summarize_inventory(inventory: pd.DataFrame) -> pd.DataFrame:
    """Count distinct strings and records per structure category.

    Args:
        inventory: Output of :func:`build_period_inventory`.

    Returns:
        A DataFrame indexed by category with ``n_strings``, ``n_records``
        and ``pct_records``.
    """
    summary = (
        inventory.groupby("structure_category")
        .agg(n_strings=("period_normalized", "size"), n_records=("n_records", "sum"))
        .reindex(STRUCTURE_CATEGORIES, fill_value=0)
    )
    summary["pct_records"] = (100 * summary["n_records"] / summary["n_records"].sum()).round(1)
    return summary


def main() -> None:
    """Build, summarize and save the Period inventory."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    met = pd.read_csv(SUBSET_PATH, usecols=["Period"], low_memory=False)
    logger.info("Loaded %d records from %s", len(met), SUBSET_PATH.name)
    logger.info("Distinct raw Period strings: %d", met["Period"].nunique())

    inventory = build_period_inventory(met["Period"])
    logger.info("Distinct normalized Period strings: %d", len(inventory))
    logger.info(
        "Strings that differed only in whitespace/dashes: %d",
        int((inventory["n_raw_variants"] > 1).sum()),
    )

    summary = summarize_inventory(inventory)
    logger.info("Records by structure category:\n%s", summary.to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    inventory.to_csv(INVENTORY_PATH, index=False)
    logger.info("Saved %s (%d rows)", INVENTORY_PATH.relative_to(OUTPUT_DIR.parent), len(inventory))


if __name__ == "__main__":
    main()
