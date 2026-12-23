"""Task 6.2: how much does a random split inflate the scores?

Evaluates every Phase 5 model (same untuned settings, same features) on
random stratified folds and compares it with the grouped folds of the main
protocol. Under random folds, records of one accession lot are in both the
training and the test part, so a model can score by recognising the lot.
The difference random - grouped estimates that lot effect.

The grouped scores are read from ``outputs/models/fold_scores.csv``
(run_05_models.py). Output: ``outputs/evaluation/random_split_*.csv``.

Run from the project root:
    .venv/bin/python compare_splits.py
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

from config import OUTPUT_DIR
from evaluation import (FOLD_SCORES_PATH, GROUP_COLUMN, METRICS, EvaluationResult,
                        evaluate_model, grouped_folds, load_training_records, random_folds,
                        summarize)
from models import MODELS

EVALUATION_DIR: Path = OUTPUT_DIR / "evaluation"
RANDOM_SCORES_PATH: Path = EVALUATION_DIR / "random_split_fold_scores.csv"
COMPARISON_PATH: Path = EVALUATION_DIR / "random_vs_grouped.csv"
# Models evaluated at the same time (each in its own process).
N_JOBS: int = 5

logger = logging.getLogger(__name__)


def lot_overlap(train: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    """Per fold, the share of test records whose lot also has training records."""
    groups = train[GROUP_COLUMN]
    return [float(groups.iloc[test].isin(set(groups.iloc[fit])).mean()) for fit, test in folds]


def compare(grouped_scores: pd.DataFrame, random_scores: pd.DataFrame) -> pd.DataFrame:
    """One row per model: grouped mean, random mean and difference of each metric."""
    grouped = summarize(grouped_scores).set_index("model")
    random = summarize(random_scores).set_index("model")
    if set(grouped.index) != set(random.index):
        raise ValueError("The two splits must cover the same models")
    table = {}
    for metric in METRICS:
        mean = f"{metric}_mean"
        table[f"{metric}_grouped"] = grouped[mean]
        table[f"{metric}_random"] = random[mean].reindex(grouped.index)
        table[f"{metric}_difference"] = table[f"{metric}_random"] - table[f"{metric}_grouped"]
    return pd.DataFrame(table).round(4).reset_index()


def _evaluate_random(name: str, train: pd.DataFrame, folds) -> EvaluationResult:
    """Evaluate one model on the random folds (runs in a worker process)."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # epochs: Task 5.8
    return evaluate_model(name, MODELS[name], train, folds)


def main() -> None:
    """Evaluate every model on random folds and save the comparison."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    folds = random_folds(train)
    logger.info("Test records whose lot is also in training: random %s, grouped %s",
                np.round(lot_overlap(train, folds), 4),
                np.round(lot_overlap(train, grouped_folds(train)), 4))
    results = Parallel(n_jobs=N_JOBS)(
        delayed(_evaluate_random)(name, train, folds) for name in MODELS)
    scores = pd.concat([r.fold_scores for r in results], ignore_index=True).round(4)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RANDOM_SCORES_PATH, index=False)
    comparison = compare(pd.read_csv(FOLD_SCORES_PATH), scores)
    comparison.to_csv(COMPARISON_PATH, index=False)
    logger.info("Random against grouped folds:\n%s", comparison.to_string(index=False))


if __name__ == "__main__":
    main()
