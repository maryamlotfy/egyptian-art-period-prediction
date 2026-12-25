"""Task 8.3: how alike are the objects of one accession lot? And the data cube.

Research question 3 of the proposal. For period, material family and object
type the script measures

* the share of lots (with at least 5 records) in which one value covers at least
  90% of the records;
* the chance that two records of the same lot have the same value,

and compares both with a shuffle that keeps the lot sizes. The effect on the
model was measured in Task 6.2 (random against grouped folds) and Task 7.2.

The data cube counts training records by period, material family and region at
every level: "ALL" in a column means that this attribute is summed up (roll-up).

Output: ``lot_agreement.csv`` and ``data_cube.csv`` in ``outputs/supporting/``.

Run from the project root:
    .venv/bin/python collection_structure.py
"""

import logging
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from config import RANDOM_SEED
from evaluation import TARGET_COLUMN, load_training_records
from feature_ladder import SUPPORTING_DIR
from features import CV_GROUP_COLUMN

AGREEMENT_PATH: Path = SUPPORTING_DIR / "lot_agreement.csv"
CUBE_PATH: Path = SUPPORTING_DIR / "data_cube.csv"

ATTRIBUTES: dict[str, str] = {"period": TARGET_COLUMN, "material family": "primary_material_family",
                              "object type": "object_type"}
MIN_LOT_RECORDS: int = 5
SAME_SHARE: float = 0.9
N_SHUFFLES: int = 200
ALL = "ALL"
NOT_RECORDED = "not recorded"

logger = logging.getLogger(__name__)


def agreement(codes: np.ndarray, lot_codes: np.ndarray) -> tuple[float, float]:
    """Share of uniform lots, and mean same-value chance of two records of a lot.

    Both are means over lots, so every lot has one vote.
    """
    counts = np.zeros((lot_codes.max() + 1, codes.max() + 1))
    np.add.at(counts, (lot_codes, codes), 1)
    size = counts.sum(axis=1)
    uniform = (counts.max(axis=1) / size >= SAME_SHARE).mean()
    pairs = (counts * (counts - 1)).sum(axis=1) / (size * (size - 1))
    return float(uniform), float(pairs.mean())


def lot_agreement(train: pd.DataFrame, n_shuffles: int = N_SHUFFLES,
                  seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Observed agreement inside lots against shuffled values, per attribute."""
    lots = train[CV_GROUP_COLUMN]
    data = train[lots.map(lots.value_counts()) >= MIN_LOT_RECORDS]
    lot_codes = pd.factorize(data[CV_GROUP_COLUMN])[0]
    random = np.random.default_rng(seed)
    rows = []
    for name, column in ATTRIBUTES.items():
        codes = pd.factorize(data[column].fillna(NOT_RECORDED))[0]
        uniform, pairs = agreement(codes, lot_codes)
        shuffled = np.array([agreement(random.permutation(codes), lot_codes)
                             for _ in range(n_shuffles)])
        rows.append({"attribute": name, "n_lots": lot_codes.max() + 1, "n_records": len(data),
                     "uniform_lots": uniform, "uniform_lots_shuffled": shuffled[:, 0].mean(),
                     "same_value_pairs": pairs, "same_value_pairs_shuffled": shuffled[:, 1].mean(),
                     "max_shuffled_pairs": shuffled[:, 1].max()})
    return pd.DataFrame(rows).round(4)


def data_cube(train: pd.DataFrame) -> pd.DataFrame:
    """Record counts for every combination of the three attributes and every roll-up."""
    table = pd.DataFrame({"period": train[TARGET_COLUMN],
                          "material_family": train["primary_material_family"].fillna(NOT_RECORDED),
                          "region": train["region_clean"].fillna(NOT_RECORDED)})
    names = list(table)
    parts = [pd.DataFrame([{"n_records": len(table)}])]
    for size in (1, 2, 3):
        parts += [table.groupby(list(keys)).size().rename("n_records").reset_index()
                  for keys in combinations(names, size)]
    cube = pd.concat(parts, ignore_index=True)
    return cube.reindex(columns=[*names, "n_records"]).fillna({name: ALL for name in names})


def main() -> None:
    """Measure the agreement, build the cube and save both."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    table = lot_agreement(train)
    table.to_csv(AGREEMENT_PATH, index=False)
    logger.info("Agreement inside lots:\n%s", table.to_string(index=False))
    cube = data_cube(train)
    cube.to_csv(CUBE_PATH, index=False)
    logger.info("Data cube: %d cells", len(cube))


if __name__ == "__main__":
    main()
