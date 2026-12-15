"""Pipeline stage 4 (Phase 4): feature counts on the cross-validation folds.

Input:  processed/egyptian_clean.csv (from run_03_clean.py).
Output: outputs/feature_counts.csv, outputs/feature_names_fold1.csv.

No feature table is saved: the transformers in features.py are fitted inside
each training fold by the Phase 5 models. This stage only reports how many
features every group produces on the real folds (see METHODOLOGY.md, Phase 4).
"""

import report_features
from pipeline import Step, run_steps

STEPS: list[Step] = [
    ("Feature groups fitted on the 5 grouped folds", report_features.main),
]


if __name__ == "__main__":
    run_steps("Stage 4 features", STEPS)
