"""Task 8.3: the feature ladder promised in the proposal.

Macro F1 with physical attributes only (A-C: material, type, size), then with
the find context (A-D), then with the acquisition history (A-E), and the full
model. A-D and the full model were scored in Task 6.5; this script runs the two
missing steps on the same 15 folds, with the same untuned models.

Input: the training records and ``outputs/evaluation/feature_fold_scores.csv``.
Output: ``ladder_fold_scores.csv`` and ``ladder_summary.csv`` in
``outputs/supporting/``.

Run from the project root:
    .venv/bin/python feature_ladder.py
"""

import logging
from pathlib import Path

import pandas as pd

from config import OUTPUT_DIR
from evaluation import load_training_records
from feature_experiments import EXPERIMENT_MODELS, FEATURE_SCORES_PATH, run_model

SUPPORTING_DIR: Path = OUTPUT_DIR / "supporting"
LADDER_SCORES_PATH: Path = SUPPORTING_DIR / "ladder_fold_scores.csv"
LADDER_PATH: Path = SUPPORTING_DIR / "ladder_summary.csv"

# Experiment name -> groups used, from the smallest feature set to the largest.
LADDER: dict[str, str] = {"only_A_to_C": "A-C", "only_A_to_D": "A-D", "only_A_to_E": "A-E",
                          "full": "A-G"}
NEW_STEPS: list[str] = ["only_A_to_C", "only_A_to_E"]

logger = logging.getLogger(__name__)


def summarize_ladder(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean Macro F1 per model and step, and the paired gain over the step before."""
    keys = ["model", "seed", "fold"]
    wide = scores.pivot(index=keys, columns="experiment", values="macro_f1")[list(LADDER)]
    gains = wide.diff(axis=1)
    rows = []
    for model in wide.index.unique("model"):
        for step, groups in LADDER.items():
            gain = gains.loc[model, step]
            rows.append({"model": model, "groups": groups,
                         "macro_f1": wide.loc[model, step].mean(), "gain": gain.mean(),
                         "folds_better": int((gain > 0).sum())})
    return pd.DataFrame(rows).round(4)


def main() -> None:
    """Score the two missing steps and join them with Task 6.5."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    new = pd.concat([run_model(model, train, NEW_STEPS) for model in EXPERIMENT_MODELS])
    saved = pd.read_csv(FEATURE_SCORES_PATH)
    saved = saved[saved["experiment"].isin(LADDER)]
    scores = pd.concat([saved, new], ignore_index=True)
    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(LADDER_SCORES_PATH, index=False)
    summary = summarize_ladder(scores)
    summary.to_csv(LADDER_PATH, index=False)
    logger.info("Feature ladder:\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
