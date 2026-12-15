"""Pipeline stage 3 (Phase 3): cleaned dataset and missing-data analysis.

Input:  processed/egyptian_labeled.csv (from run_02_labels.py).
Output: processed/egyptian_clean.csv and the Phase 3 tables and figure in
outputs/ (see METHODOLOGY.md, Phase 3).
"""

import analyze_missing_data
import build_clean_dataset
from pipeline import Step, run_steps

STEPS: list[Step] = [
    ("3.1-3.6, 3.8, 4.8 Cleaned dataset (validated)", build_clean_dataset.main),
    ("3.7 Missing-data analysis", analyze_missing_data.main),
]


if __name__ == "__main__":
    run_steps("Stage 3 clean", STEPS)
