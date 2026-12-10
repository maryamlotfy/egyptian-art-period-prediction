"""Phase 2, Task 2.2: apply the period-mapping rules and validate them.

Outputs (all in outputs/):

* ``period_mapping.csv``: one row per distinct Period string with its
  corrected text, eras, mapping status and record count. This is the
  reviewable "rule book" applied to the data.
* ``period_mapping_changes.csv``: strings whose label differs from the
  first-pass rule in explore2.py.
* ``period_date_check.csv``: date summary per mapped era, used to check that
  the mapping is chronologically sensible.

The date columns are used here only to *validate labels*. They are never used
as model features (they would leak the target).

Run from the project root:
    .venv/bin/python build_period_mapping.py
"""

import logging

import pandas as pd

from config import OUTPUT_DIR, PROCESSED_DIR
from inventory_periods import legacy_first_pass_label
from period_mapping import ERA_INDEX, MAPPING_STATUSES, map_period

SUBSET_PATH = PROCESSED_DIR / "met_egyptian_raw_subset.csv"
MAPPING_PATH = OUTPUT_DIR / "period_mapping.csv"
CHANGES_PATH = OUTPUT_DIR / "period_mapping_changes.csv"
DATE_CHECK_PATH = OUTPUT_DIR / "period_date_check.csv"

# Names used by the first-pass rule -> names used by the new mapping.
LEGACY_TO_ERA: dict[str, str] = {
    "First Intermediate": "First Intermediate Period",
    "Second Intermediate": "Second Intermediate Period",
    "Third Intermediate": "Third Intermediate Period",
    "Ptolemaic": "Ptolemaic Period",
    "Roman": "Roman Period",
    "Coptic": "Late Antique",
    "Byzantine": "Late Antique",
}

logger = logging.getLogger(__name__)


def build_mapping_table(period: pd.Series) -> pd.DataFrame:
    """Map every distinct Period string once and attach record counts.

    Args:
        period: The raw ``Period`` column.

    Returns:
        One row per distinct raw string (see ``map_period`` for columns),
        plus ``n_records`` and ``legacy_first_pass``.
    """
    counts = period.value_counts(dropna=False)
    rows = []
    for raw, n_records in counts.items():
        row = map_period(raw)
        row["n_records"] = int(n_records)
        rows.append(row)
    table = pd.DataFrame(rows)
    # Several raw spellings can share one normalized string: merge them.
    table = (
        table.groupby("period_normalized", as_index=False, dropna=False)
        .agg({**{c: "first" for c in table.columns if c not in ("period_normalized", "n_records")},
              "n_records": "sum"})
    )
    legacy = table["period_normalized"].map(legacy_first_pass_label)
    table["legacy_first_pass"] = legacy.replace(LEGACY_TO_ERA)
    return table.sort_values("n_records", ascending=False).reset_index(drop=True)


def label_changes(table: pd.DataFrame) -> pd.DataFrame:
    """Rows where the new single-period label differs from the first pass.

    Only the *single-period label* is compared: the first pass's
    "Multi-period"/"Unmatched" and the new mapping's non-``single_era``
    statuses all mean "no single label" (compared as "no label"), so a mere
    difference in status names is not counted as a change.
    """
    no_label = "no label"
    legacy = table["legacy_first_pass"].replace(
        {"Multi-period": no_label, "Unmatched": no_label}
    )
    new = table["major_period"].fillna(no_label)
    changed = table[legacy != new].copy()
    changed["legacy_label"] = legacy[changed.index]
    changed["new_label"] = new[changed.index]
    return changed[
        ["period_normalized", "n_records", "legacy_label", "new_label",
         "mapping_status", "eras_mentioned"]
    ]


def date_check(met: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Summarize Object Begin/End Dates for each mapped era.

    Only confidently mapped records are used (single era, not uncertain, not
    open-ended), so the table shows what each label means in calendar years.

    Returns:
        One row per era, in chronological order, with record count and the
        median and 5th/95th percentiles of begin and end dates (years; negative
        = BCE).
    """
    lookup = table.set_index("period_normalized")
    mapped = lookup.loc[met["period_normalized"]].reset_index(drop=True)
    confident = (
        (mapped["mapping_status"] == "single_era")
        & ~mapped["is_uncertain"].astype(bool)
        & ~mapped["has_open_bound"].astype(bool)
    )
    data = met.loc[confident.values, ["Object Begin Date", "Object End Date"]].copy()
    data["era"] = mapped.loc[confident, "major_period"].values
    summary = data.groupby("era").agg(
        n_records=("era", "size"),
        begin_p05=("Object Begin Date", lambda s: s.quantile(0.05)),
        begin_median=("Object Begin Date", "median"),
        end_median=("Object End Date", "median"),
        end_p95=("Object End Date", lambda s: s.quantile(0.95)),
    )
    summary = summary.loc[sorted(summary.index, key=ERA_INDEX.__getitem__)]
    return summary.round(0).astype(int)


def log_record_summary(met: pd.DataFrame, table: pd.DataFrame) -> None:
    """Log how many records fall in each status and each single era."""
    status_counts = (
        table.groupby("mapping_status")["n_records"].sum()
        .reindex(MAPPING_STATUSES, fill_value=0)
    )
    logger.info("Records by mapping status:\n%s", status_counts.to_string())

    single = table[table["mapping_status"] == "single_era"].copy()
    single["certainty"] = "certain"
    single.loc[single["is_uncertain"] | single["has_open_bound"], "certainty"] = (
        "uncertain_or_open"
    )
    era_counts = single.pivot_table(
        index="major_period", columns="certainty", values="n_records",
        aggfunc="sum", fill_value=0,
    )
    era_counts = era_counts.loc[sorted(era_counts.index, key=ERA_INDEX.__getitem__)]
    era_counts["total"] = era_counts.sum(axis=1)
    logger.info("Single-era records by major period:\n%s", era_counts.to_string())


def main() -> None:
    """Build, validate and save the period mapping."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    met = pd.read_csv(
        SUBSET_PATH, usecols=["Period", "Object Begin Date", "Object End Date"],
        low_memory=False,
    )
    table = build_mapping_table(met["Period"])
    met["period_normalized"] = met["Period"].map(lambda p: map_period(p)["period_normalized"])
    logger.info("Mapped %d distinct strings covering %d records",
                len(table), int(table["n_records"].sum()))

    unmapped = table[table["mapping_status"] == "unmapped"]
    if not unmapped.empty:
        logger.warning("Unmapped strings:\n%s", unmapped[["period_normalized", "n_records"]])

    log_record_summary(met, table)

    changes = label_changes(table)
    logger.info("Strings whose label changed vs. the first pass: %d (%d records)",
                len(changes), int(changes["n_records"].sum()))

    dates = date_check(met, table)
    logger.info("Date check (confident single-era records):\n%s", dates.to_string())
    medians_in_order = dates["begin_median"].is_monotonic_increasing
    logger.info("Era begin-date medians are in chronological order: %s", medians_in_order)

    OUTPUT_DIR.mkdir(exist_ok=True)
    table.to_csv(MAPPING_PATH, index=False)
    changes.to_csv(CHANGES_PATH, index=False)
    dates.to_csv(DATE_CHECK_PATH)
    logger.info("Saved %s, %s, %s", MAPPING_PATH.name, CHANGES_PATH.name, DATE_CHECK_PATH.name)


if __name__ == "__main__":
    main()
