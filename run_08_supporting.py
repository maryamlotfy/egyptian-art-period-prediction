"""Pipeline stage 8 (Phase 8): supporting analyses.

Input:  processed/egyptian_clean.csv (run_03_clean.py) and
outputs/evaluation/ (run_06_evaluation.py).
Output: outputs/supporting/ and figures. The README summarizes the results.
"""

import association_rules
import collection_structure
import feature_ladder
import missing_patterns
import plot_supporting
from pipeline import Step, run_steps

STEPS: list[Step] = [
    ("Association rules (Task 8.1)", association_rules.main),
    ("Missing data by type and acquisition (Task 8.2)", missing_patterns.main),
    ("Lot agreement and data cube (Task 8.3)", collection_structure.main),
    ("Feature ladder (Task 8.3)", feature_ladder.main),
    ("Phase 8 figures", plot_supporting.main),
]


if __name__ == "__main__":
    run_steps("Stage 8 supporting analyses", STEPS)
