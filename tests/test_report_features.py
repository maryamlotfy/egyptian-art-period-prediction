"""Tests for report_features.py (Phase 4)."""

import pandas as pd

from features import MATERIAL_COLUMNS, material_transformer
from report_features import report_fold


def test_report_fold_counts_held_out_infrequent():
    fit_part = pd.DataFrame([("faience", "faience", "faience", 1)] * 3
                            + [("limestone", "stone", "limestone", 1)] * 3
                            + [("wool", "textile", "wool", 1)],  # rare -> "infrequent" exists
                            columns=list(MATERIAL_COLUMNS))
    held_out = pd.DataFrame([("faience", "faience", "faience", 1),
                             ("obsidian", "stone", "obsidian", 1)],
                            columns=list(MATERIAL_COLUMNS))
    counts, n_infrequent, names = report_fold(material_transformer(min_count=2),
                                              fit_part, held_out)
    assert n_infrequent == 1  # obsidian was never seen during fit
    assert counts.sum() == len(names)
    assert names.set_index("feature").loc["contains__faience", "pct_nonzero_fit"] == 42.86  # 3 of 7
