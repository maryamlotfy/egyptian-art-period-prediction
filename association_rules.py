"""Task 8.1: association rules "attributes -> period".

Research question 1 of the proposal: which combinations of material, object
type and find spot characterize each period?

Every training record becomes a transaction, a set of items such as
``material=faience`` or ``place=Lisht North``. Missing values give no item.
FP-growth (mlxtend) finds the frequent item sets *inside each period*, so that
small periods are not hidden by the New Kingdom. An item set X becomes the rule
"X -> period":

* coverage: share of the period's records that contain X;
* confidence: share of the records with X that belong to the period;
* lift: confidence divided by the period's share of all records.

The limits below were fixed before the first run. The same rule is also counted
with one vote per accession lot: ``lot_confidence`` is the mean, over the lots
that contain X, of the share of their X-records that belong to the period.

Rules describe the training records. They are not tested on new objects, and
they are not used by the model.

Output: ``rules.csv`` and ``rules_per_period.csv`` in ``outputs/supporting/``.

Run from the project root:
    .venv/bin/python association_rules.py
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth

from acquisition import acquisition_methods
from evaluation import TARGET_COLUMN, load_training_records
from feature_ladder import SUPPORTING_DIR
from features import CV_GROUP_COLUMN
from final_model import PER_CLASS_PATH
from period_mapping import CLASSES

RULES_PATH: Path = SUPPORTING_DIR / "rules.csv"
PERIODS_PATH: Path = SUPPORTING_DIR / "rules_per_period.csv"

MIN_COVERAGE: float = 0.05     # of the period's records
MIN_RECORDS: int = 20          # as in the features (MIN_CATEGORY_COUNT)
MIN_LOTS: int = 5              # as for the title words (MIN_GROUP_COUNT)
MIN_CONFIDENCE: float = 0.5
MIN_LIFT: float = 1.5
MAX_ITEMS: int = 3
# A longer rule must beat every shorter rule inside it by this much confidence.
MIN_IMPROVEMENT: float = 0.05

# Quartiles of the largest dimension, rounded (cm).
SIZE_EDGES: tuple[float, ...] = (0, 2, 6, 14, np.inf)
SIZE_LABELS: tuple[str, ...] = ("up to 2 cm", "2-6 cm", "6-14 cm", "over 14 cm")
# Kinds of items that describe the find place or the museum, not the object.
CONTEXT_KINDS: frozenset[str] = frozenset({"region", "place", "acquired"})

logger = logging.getLogger(__name__)


def record_items(train: pd.DataFrame) -> pd.DataFrame:
    """0/1 table (bool), one column per item that occurs in enough records."""
    values = pd.DataFrame({
        "material": train["primary_material"].replace("unknown", pd.NA),
        "type": train["object_type"].replace("unknown", pd.NA),
        "size": pd.cut(train["dim_max_cm"], SIZE_EDGES, labels=SIZE_LABELS).astype(object),
        "region": train["region_clean"],
        "place": train["subregion_clean"],
        "acquired": acquisition_methods(train["credit_line_clean"]),
    }, index=train.index)
    items = pd.get_dummies(values, prefix_sep="=", dtype=bool)
    return items.loc[:, items.sum() >= MIN_RECORDS]


def lot_confidence(in_period: np.ndarray, lots: np.ndarray) -> float:
    """Mean over lots of the share of records in the period (one vote per lot)."""
    return float(pd.Series(in_period).groupby(lots).mean().mean())


def period_rules(items: pd.DataFrame, labels: pd.Series, lots: pd.Series,
                 period: str) -> pd.DataFrame:
    """All rules "X -> period" above the limits, before removing longer copies."""
    member = labels.eq(period).to_numpy()
    base, lot_base = member.mean(), lot_confidence(member, lots.to_numpy())
    frequent = fpgrowth(items[member], min_support=MIN_COVERAGE, use_colnames=True,
                        max_len=MAX_ITEMS)
    rows = []
    for found in frequent["itemsets"]:
        if {"region", "place"} <= {item.split("=")[0] for item in found}:
            continue  # a place lies in one region: the pair says nothing new
        match = items[list(found)].all(axis=1).to_numpy()
        hits = match & member
        confidence = hits.sum() / match.sum()
        lot_counts = lots[hits].value_counts()
        if (hits.sum() < MIN_RECORDS or len(lot_counts) < MIN_LOTS
                or confidence < MIN_CONFIDENCE or confidence / base < MIN_LIFT):
            continue
        by_lot = lot_confidence(member[match], lots.to_numpy()[match])
        rows.append({"period": period, "items": found, "records": int(hits.sum()),
                     "lots": len(lot_counts), "coverage": hits.sum() / member.sum(),
                     "confidence": confidence, "lift": confidence / base,
                     "largest_lot_share": lot_counts.iloc[0] / hits.sum(),
                     "lot_confidence": by_lot, "lot_lift": by_lot / lot_base})
    return pd.DataFrame(rows)


def drop_redundant(rules: pd.DataFrame) -> pd.DataFrame:
    """Keep a rule only if it clearly beats every shorter rule inside it."""
    confidence = dict(zip(rules["items"], rules["confidence"]))
    keep = [all(row.confidence >= other + MIN_IMPROVEMENT
                for shorter, other in confidence.items() if shorter < row.items)
            for row in rules.itertuples()]
    return rules[keep]


def find_rules(items: pd.DataFrame, labels: pd.Series, lots: pd.Series) -> pd.DataFrame:
    """The final rules of every period, highest coverage first."""
    parts = [period_rules(items, labels, lots, period) for period in CLASSES]
    rules = pd.concat([drop_redundant(part) for part in parts if len(part)], ignore_index=True)
    rules["about"] = ["context" if {i.split("=")[0] for i in found} & CONTEXT_KINDS else "object"
                      for found in rules["items"]]
    rules["holds_per_lot"] = ((rules["lot_confidence"] >= MIN_CONFIDENCE)
                              & (rules["lot_lift"] >= MIN_LIFT))
    order = pd.Categorical(rules["period"], CLASSES, ordered=True)
    return (rules.assign(order=order)
            .sort_values(["order", "coverage"], ascending=[True, False], ignore_index=True)
            .drop(columns="order"))


def period_summary(rules: pd.DataFrame, items: pd.DataFrame, labels: pd.Series,
                   f1: pd.Series) -> pd.DataFrame:
    """Number of rules, records covered by any rule, and the model's F1, per period."""
    rows = []
    for period in CLASSES:
        part, member = rules[rules["period"] == period], labels.eq(period)
        covered = pd.Series(False, index=items.index)
        for found in part["items"]:
            covered |= items[list(found)].all(axis=1)
        rows.append({"period": period, "records": int(member.sum()), "rules": len(part),
                     "object_rules": int((part["about"] == "object").sum()),
                     "hold_per_lot": int(part["holds_per_lot"].sum()),
                     "covered": covered[member].mean(), "model_f1": f1[period]})
    return pd.DataFrame(rows).round(4)


def main() -> None:
    """Find the rules, count them per period and save both tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    items, labels = record_items(train), train[TARGET_COLUMN]
    rules = find_rules(items, labels, train[CV_GROUP_COLUMN].astype(str))
    f1 = pd.read_csv(PER_CLASS_PATH).set_index("class_label")["f1"]
    summary = period_summary(rules, items, labels, f1)
    rules["items"] = [" + ".join(sorted(found)) for found in rules["items"]]
    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    rules.round(4).to_csv(RULES_PATH, index=False)
    summary.to_csv(PERIODS_PATH, index=False)
    logger.info("%d items, %d rules\n%s", items.shape[1], len(rules),
                summary.to_string(index=False))


if __name__ == "__main__":
    main()
