"""Pipeline stage 7 (Phase 7): what do the errors reveal about the collection?

Input:  processed/egyptian_clean.csv (run_03_clean.py) and
outputs/evaluation/ (run_06_evaluation.py).
Output: outputs/interpretation/ and figures.

The confident errors (Task 7.6) ask the Met's public API for image addresses
that are not stored yet; without a connection the step still works. See
METHODOLOGY.md for the methods and RESULTS.md for the results.
"""

import confident_errors
import documentation_bias
import error_analysis
import feature_importance
import fold_models
import lot_effects
import name_check
import plot_interpretation
import range_check
from pipeline import Step, run_steps

# fold_models must run first: the other steps use its models or predictions.
STEPS: list[Step] = [
    ("Fold models of the final model", fold_models.main),
    ("Error analysis (Task 7.1)", error_analysis.main),
    ("Lot effects (Task 7.2)", lot_effects.main),
    ("Permutation importance (Task 7.3)", feature_importance.main),
    ("Documentation bias (Task 7.4)", documentation_bias.main),
    ("Roughly dated objects and copies (Task 7.5)", range_check.main),
    ("Confident errors for review (Task 7.6)", confident_errors.main),
    ("Personal names in titles (check after 7.6)", name_check.main),
    ("Phase 7 figures", plot_interpretation.main),
]


if __name__ == "__main__":
    run_steps("Stage 7 interpretation", STEPS)
