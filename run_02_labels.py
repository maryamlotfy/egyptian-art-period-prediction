"""Pipeline stage 2 (Phase 2): period mapping and the labelled dataset.

Input:  processed/met_egyptian_raw_subset.csv (from run_01_subset.py).
Output: processed/egyptian_labeled.csv and the Phase 2 tables and figure in
outputs/ (see METHODOLOGY.md, Phase 2).
"""

import analyze_ambiguous_periods
import analyze_rare_classes
import build_labeled_dataset
import build_period_mapping
import inventory_periods
import plot_class_distribution
from pipeline import Step, run_steps

STEPS: list[Step] = [
    ("2.1 Period inventory", inventory_periods.main),
    ("2.2 Period mapping and validation", build_period_mapping.main),
    ("2.3 Ambiguous and multi-period records", analyze_ambiguous_periods.main),
    ("2.4 Rare classes", analyze_rare_classes.main),
    ("2.5-2.6 Labelled dataset (validated)", build_labeled_dataset.main),
    ("2.6 Class-distribution figure", plot_class_distribution.main),
]


if __name__ == "__main__":
    run_steps("Stage 2 labels", STEPS)
