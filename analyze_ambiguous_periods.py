"""Phase 2, Task 2.3: investigate multi-period and uncertain records.

Questions answered:

1. How wide are the multi-period spans (adjacent periods or far apart)?
2. How uncertain are the single-period labels?
3. Would excluding ambiguous records from training bias the data, i.e.
   are they concentrated in particular object types, lots, or poorly
   documented records?

Outputs (all in outputs/):

* ``label_groups.csv``: records per label group.
* ``multi_era_spans.csv``: records per (start era, end era) pair.
* ``ambiguity_by_object_type.csv``: share of each label group per object type.
* ``ambiguity_documentation.csv``: missing find-context fields per label group.

Run from the project root:
    .venv/bin/python analyze_ambiguous_periods.py
"""

import logging

import pandas as pd

from config import OUTPUT_DIR, PROCESSED_DIR
from period_mapping import (
    ERA_INDEX,
    LABEL_GROUPS,
    assign_label_group,
    assign_record_role,
    class_label,
    map_period,
)

SUBSET_PATH = PROCESSED_DIR / "met_egyptian_raw_subset.csv"

# Find-context fields whose missingness indicates how well documented a
# record is (used only for this comparison, not as features yet).
CONTEXT_FIELDS: tuple[str, ...] = ("Excavation", "Locale", "Region", "Dimensions")

# Object types with at least this many records are shown in the comparison;
# smaller types give unstable percentages.
MIN_RECORDS_PER_TYPE = 150

logger = logging.getLogger(__name__)


def provisional_object_type(object_name: pd.Series) -> pd.Series:
    """First segment of Object Name, lower-cased ("Amulet, Isis" -> "amulet").

    Provisional: plurals ("bead"/"beads") and variants are not merged yet.
    Proper object-type extraction is a Phase 3 task.
    """
    return (
        object_name.fillna("unknown").astype(str)
        .str.replace(r"[\r\n]+", " ", regex=True)
        .str.split(r"[,;]").str[0].str.strip().str.lower()
    )


def add_label_columns(met: pd.DataFrame) -> pd.DataFrame:
    """Attach the period mapping and label group to every record.

    Each distinct Period string is mapped once and the result is joined back,
    which is much faster than mapping 28,000 rows one by one.

    Returns:
        A copy of ``met`` with the ``map_period`` columns, ``label_group``,
        ``class_label`` (the classification target, Task 2.4),
        ``record_role`` (train / range_check / separate_analysis / excluded),
        ``span_width`` (eras between start and end; 0 for a single era),
        ``date_span`` (End − Begin date, years) and ``object_type``.
    """
    mapped = {raw: map_period(raw) for raw in met["Period"].unique()}
    for row in mapped.values():
        row["label_group"] = assign_label_group(row)
        row["record_role"] = assign_record_role(row["label_group"], row["major_period"])
        row["class_label"] = (
            class_label(row["major_period"]) if row["record_role"] == "train" else None
        )
    labels = pd.DataFrame([mapped[raw] for raw in met["Period"]], index=met.index)
    result = pd.concat([met, labels], axis=1)
    has_eras = result["era_start"].notna()
    result["span_width"] = pd.NA
    result.loc[has_eras, "span_width"] = (
        result.loc[has_eras, "era_end"].map(ERA_INDEX)
        - result.loc[has_eras, "era_start"].map(ERA_INDEX)
    )
    result["date_span"] = result["Object End Date"] - result["Object Begin Date"]
    result["object_type"] = provisional_object_type(result["Object Name"])
    return result


def summarize_label_groups(labeled: pd.DataFrame) -> pd.DataFrame:
    """Records, share and median date span per label group."""
    summary = labeled.groupby("label_group").agg(
        n_records=("label_group", "size"),
        median_date_span_years=("date_span", "median"),
    ).reindex(LABEL_GROUPS).dropna(how="all")
    summary["pct_records"] = (100 * summary["n_records"] / len(labeled)).round(1)
    return summary


def multi_era_spans(labeled: pd.DataFrame) -> pd.DataFrame:
    """Count multi-era records per (start, end) pair, with the span width."""
    multi = labeled[labeled["label_group"] == "multi_era"]
    spans = (
        multi.groupby(["era_start", "era_end", "span_width"])
        .size().rename("n_records").reset_index()
        .sort_values("n_records", ascending=False)
    )
    spans["pct_of_multi"] = (100 * spans["n_records"] / len(multi)).round(1)
    return spans.reset_index(drop=True)


def ambiguity_by_object_type(labeled: pd.DataFrame) -> pd.DataFrame:
    """Percentage of each label group within each common object type.

    Returns:
        One row per object type with at least ``MIN_RECORDS_PER_TYPE``
        records, sorted by the multi-era share.
    """
    shares = pd.crosstab(labeled["object_type"], labeled["label_group"], normalize="index")
    shares = (100 * shares).round(1)
    counts = labeled["object_type"].value_counts().rename("n_records")
    table = shares.join(counts)
    table = table[table["n_records"] >= MIN_RECORDS_PER_TYPE]
    return table.sort_values("multi_era", ascending=False)


def documentation_by_group(labeled: pd.DataFrame) -> pd.DataFrame:
    """Percentage of records missing each find-context field, per label group."""
    missing = labeled[list(CONTEXT_FIELDS)].isna().mul(100)
    missing["label_group"] = labeled["label_group"]
    table = missing.groupby("label_group").mean().round(1).reindex(LABEL_GROUPS)
    return table.dropna(how="all").add_prefix("pct_missing_")


def main() -> None:
    """Run the Task 2.3 analysis and save the tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    met = pd.read_csv(SUBSET_PATH, low_memory=False)
    labeled = add_label_columns(met)

    groups = summarize_label_groups(labeled)
    spans = multi_era_spans(labeled)
    by_type = ambiguity_by_object_type(labeled)
    documentation = documentation_by_group(labeled)

    logger.info("Label groups:\n%s", groups.to_string())
    width_counts = spans.groupby("span_width")["n_records"].sum()
    logger.info("Multi-era records by span width (1 = adjacent eras):\n%s",
                width_counts.to_string())
    logger.info("Most common multi-era spans:\n%s", spans.head(8).to_string(index=False))
    logger.info("Object types by multi-era share (%%):\n%s",
                by_type[["n_records", "certain_single", "multi_era"]].head(10).to_string())
    logger.info("Missing find context by label group (%%):\n%s", documentation.to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    groups.to_csv(OUTPUT_DIR / "label_groups.csv")
    spans.to_csv(OUTPUT_DIR / "multi_era_spans.csv", index=False)
    by_type.to_csv(OUTPUT_DIR / "ambiguity_by_object_type.csv")
    documentation.to_csv(OUTPUT_DIR / "ambiguity_documentation.csv")
    logger.info("Saved 4 tables to %s", OUTPUT_DIR.name)


if __name__ == "__main__":
    main()
