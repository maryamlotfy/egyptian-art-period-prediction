"""Task 8.2: who is documented better? Missing values by type and acquisition.

Research question 2 of the proposal: are certain periods, object types or
acquisition methods systematically better documented than others? Task 3.7
answered it for the period; this script adds the object type and the
acquisition method, and asks whether the period still matters among objects
acquired in the same way.

Strength of association: Cramér's V (0 = none, 1 = complete). The chi-square
p-values are saved because the proposal promised them, but records of one lot
are not independent, so the p-values are far too small to rely on.

Output: ``missing_association.csv``, ``missing_by_group.csv`` and
``missing_within_method.csv`` in ``outputs/supporting/``.

Run from the project root:
    .venv/bin/python missing_patterns.py
"""

import logging
from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency

from acquisition import acquisition_methods
from analyze_missing_data import cramers_v, missing_indicators
from evaluation import TARGET_COLUMN, load_training_records
from feature_ladder import SUPPORTING_DIR
from features import CV_GROUP_COLUMN

ASSOCIATION_PATH: Path = SUPPORTING_DIR / "missing_association.csv"
GROUPS_PATH: Path = SUPPORTING_DIR / "missing_by_group.csv"
WITHIN_PATH: Path = SUPPORTING_DIR / "missing_within_method.csv"

# Fields of ``analyze_missing_data.FEATURE_SOURCES`` -> short names.
FIELDS: dict[str, str] = {
    "size, dim_max_cm (C)": "size", "Region (D)": "region", "Subregion (D)": "subregion",
    "Excavation (D)": "excavation", "Locale (D)": "locale", "Tags (F)": "tags"}
N_TYPES: int = 20           # most frequent object types; the rest is "other"
MIN_METHOD_RECORDS: int = 300

logger = logging.getLogger(__name__)


def factors(train: pd.DataFrame, n_types: int = N_TYPES) -> pd.DataFrame:
    """Period, object type (most frequent ones) and acquisition method per record."""
    frequent = train["object_type"].value_counts().index[:n_types]
    return pd.DataFrame({
        "period": train[TARGET_COLUMN],
        "object type": train["object_type"].where(train["object_type"].isin(frequent), "other"),
        "acquisition": acquisition_methods(train["credit_line_clean"]).fillna("missing"),
    })


def association(missing: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Cramér's V and chi-square test for every field and factor."""
    rows = []
    for field in missing:
        for factor in groups:
            test = chi2_contingency(pd.crosstab(missing[field], groups[factor]), correction=False)
            rows.append({"field": field, "factor": factor, "pct_missing": 100 * missing[field].mean(),
                         "cramers_v": cramers_v(missing[field], groups[factor]),
                         "chi2": test.statistic, "dof": test.dof, "p_value": test.pvalue})
    return pd.DataFrame(rows).round({"pct_missing": 1, "cramers_v": 3, "chi2": 1})


def rates_by_group(missing: pd.DataFrame, groups: pd.DataFrame, lots: pd.Series) -> pd.DataFrame:
    """% missing per group: over records, and with one vote per accession lot."""
    parts = []
    for factor in groups:
        keys = groups[factor]
        table = missing.groupby(keys).mean() * 100
        per_lot = (missing.groupby([keys, lots]).mean() * 100).groupby(level=0).mean()
        table = table.join(per_lot.add_suffix("_lots"))
        table.insert(0, "n_lots", lots.groupby(keys).nunique())
        table.insert(0, "n_records", keys.value_counts())
        table.insert(0, "factor", factor)
        parts.append(table.rename_axis("group").reset_index())
    return pd.concat(parts, ignore_index=True).round(1)


def within_method(missing: pd.DataFrame, groups: pd.DataFrame,
                  min_records: int = MIN_METHOD_RECORDS) -> pd.DataFrame:
    """Cramér's V with the period among records of one acquisition method."""
    rows = []
    for method, index in groups.groupby("acquisition").groups.items():
        if len(index) >= min_records:
            rows.append({"acquisition": method, "n_records": len(index),
                         **{field: cramers_v(missing.loc[index, field], groups.loc[index, "period"])
                            for field in missing}})
    return pd.DataFrame(rows).round(3)


def main() -> None:
    """Measure the associations and save the three tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    missing = missing_indicators(train)[list(FIELDS)].rename(columns=FIELDS)
    groups = factors(train)
    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    table = association(missing, groups)
    table.to_csv(ASSOCIATION_PATH, index=False)
    rates_by_group(missing, groups, train[CV_GROUP_COLUMN]).to_csv(GROUPS_PATH, index=False)
    within = within_method(missing, groups)
    within.to_csv(WITHIN_PATH, index=False)
    logger.info("Cramér's V:\n%s", table.pivot(index="field", columns="factor",
                                               values="cramers_v").to_string())
    logger.info("V with the period inside one acquisition method:\n%s",
                within.to_string(index=False))


if __name__ == "__main__":
    main()
