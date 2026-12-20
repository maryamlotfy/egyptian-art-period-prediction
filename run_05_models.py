"""Pipeline stage 5 (Phase 5): evaluate the classification models.

Input:  processed/egyptian_clean.csv (from run_03_clean.py).
Output: outputs/models/ (per-fold scores, model summary, and for each model
its out-of-fold predictions, per-class table and confusion matrix), plus the
top levels of the fold-1 decision tree (outputs/models/ and outputs/figures/).

See EXPERIMENTS.md for the evaluation protocol and RESULTS.md for the results.
"""

import inspect_tree
import models
from pipeline import Step, run_steps

STEPS: list[Step] = [
    ("Models on the 5 grouped folds", models.main),
    ("Top levels of the fold-1 decision tree", inspect_tree.main),
]


if __name__ == "__main__":
    run_steps("Stage 5 models", STEPS)
