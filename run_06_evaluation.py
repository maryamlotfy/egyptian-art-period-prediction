"""Pipeline stage 6 (Phase 6): checks and optimization of the evaluation.

Input:  processed/egyptian_clean.csv (run_03_clean.py) and
outputs/models/fold_scores.csv (run_05_models.py).
Output: outputs/evaluation/.

See EXPERIMENTS.md for the protocols and RESULTS.md for the results.
"""

import compare_splits
import feature_experiments
import final_model
import label_permutation
import plot_evaluation
import repeat_seeds
import tuning
from pipeline import Step, run_steps

# Order matters: label_permutation reads the random-fold scores of
# compare_splits, repeat_seeds reads the tuned scores, and feature_experiments
# reads the predictions saved by repeat_seeds.
STEPS: list[Step] = [
    ("Random against grouped folds (Task 6.2)", compare_splits.main),
    ("Label-permutation check (Task 6.1)", label_permutation.main),
    ("Nested grouped tuning (Task 6.3)", tuning.main),
    ("Three different splits (Task 6.4)", repeat_seeds.main),
    ("Feature experiments (Tasks 6.5, 6.6)", feature_experiments.main),
    ("Final model (Task 6.7)", final_model.main),
    ("Phase 6 figures (Task 6.7)", plot_evaluation.main),
]


if __name__ == "__main__":
    run_steps("Stage 6 evaluation", STEPS)
