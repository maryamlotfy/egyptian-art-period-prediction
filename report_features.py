"""Phase 4: fit each feature group inside the real CV folds and report it.

This script trains no model. For every feature group in
:data:`FEATURE_GROUPS`, :data:`DIAGNOSTIC_GROUPS` and :data:`LEAKAGE_PROBES`,
and every StratifiedGroupKFold fold of the training records, it fits the
group's transformer on the fold's training part only
(as Phase 5 will) and records:

* how many features the group produces, per block;
* how many held-out records have a value the fit treated as rare or never
  saw (they land in the "infrequent" column).

The numbers differ a little between folds, because each fold learns its own
list of frequent categories. That is expected and is the point: the feature
set is part of what is learned.

Outputs:
    ``outputs/feature_counts.csv``: features per group, block and fold.
    ``outputs/feature_names_fold1.csv``: every feature of fold 1 with the
        share of fold-1 training records in which it is non-zero.

Run from the project root (after build_clean_dataset.py):
    .venv/bin/python report_features.py
"""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold

from config import N_FOLDS, OUTPUT_DIR, PROCESSED_DIR, RANDOM_SEED
from features import (acquisition_transformer, documentation_transformer, features_per_block,
                      find_context_transformer, leakage_probe_transformer,
                      material_transformer, object_type_transformer,
                      record_metadata_transformer, size_transformer,
                      title_text_transformer)

CLEAN_PATH = PROCESSED_DIR / "egyptian_clean.csv"
COUNTS_PATH = OUTPUT_DIR / "feature_counts.csv"
NAMES_PATH = OUTPUT_DIR / "feature_names_fold1.csv"

# Feature groups implemented so far: name -> function returning an unfitted transformer.
FEATURE_GROUPS: dict[str, Callable[[], ColumnTransformer]] = {
    "A_material": material_transformer,
    "B_object_type": object_type_transformer,
    "C_size": size_transformer,
    "D_find_context": find_context_transformer,
    "E_acquisition": acquisition_transformer,
    "F_documentation": documentation_transformer,
    "G_title_text": title_text_transformer,
}

# Groups built only for diagnostic experiments in Phase 6, not for the main model.
DIAGNOSTIC_GROUPS: dict[str, Callable[[], ColumnTransformer]] = {
    "F2_record_metadata": record_metadata_transformer,
}

# Columns that reveal the period (Task 4.7): only for the Phase 6 experiment
# that measures how much leakage would inflate the scores.
LEAKAGE_PROBES: dict[str, Callable[[], ColumnTransformer]] = {
    "L_leakage_probe": leakage_probe_transformer,
}

INFREQUENT_SUFFIX = "_infrequent_sklearn"

logger = logging.getLogger(__name__)


def grouped_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """The project's CV folds: StratifiedGroupKFold on ``class_label`` / ``cv_group``."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    return list(splitter.split(train, train["class_label"], groups=train["cv_group"]))


def report_fold(transformer: ColumnTransformer, fit_part: pd.DataFrame,
                held_out: pd.DataFrame) -> tuple[pd.Series, int, pd.DataFrame]:
    """Fit on ``fit_part`` only, transform both parts, and summarise.

    Returns:
        ``(counts, n_held_out_infrequent, names)``: features per block; the
        number of held-out records with a non-zero "infrequent" feature; and
        one row per feature with its non-zero share in ``fit_part``.

    Raises:
        ValueError: If the output contains NaN or infinite values.
    """
    fitted = transformer.fit(fit_part)
    names = fitted.get_feature_names_out()
    fit_matrix = fitted.transform(fit_part)
    held_matrix = fitted.transform(held_out)
    for matrix in (fit_matrix, held_matrix):
        if not np.isfinite(matrix).all():
            raise ValueError("Feature matrix contains NaN or infinite values")
    infrequent = [i for i, name in enumerate(names) if name.endswith(INFREQUENT_SUFFIX)]
    n_held_out_infrequent = int((held_matrix[:, infrequent] != 0).any(axis=1).sum())
    shares = pd.DataFrame({"feature": names,
                           "pct_nonzero_fit": (fit_matrix != 0).mean(axis=0) * 100})
    return features_per_block(names), n_held_out_infrequent, shares.round({"pct_nonzero_fit": 2})


def main() -> None:
    """Report every feature group on every fold and save the tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = pd.read_csv(CLEAN_PATH, low_memory=False)
    train = data[data["modeling_role"] == "train"].reset_index(drop=True)
    folds = grouped_folds(train)
    logger.info("Training records: %d in %d folds", len(train), len(folds))

    rows, fold1_names = [], []
    for group, make_transformer in {**FEATURE_GROUPS, **DIAGNOSTIC_GROUPS, **LEAKAGE_PROBES}.items():
        for fold, (fit_index, held_index) in enumerate(folds, start=1):
            counts, n_infrequent, names = report_fold(
                make_transformer(), train.iloc[fit_index], train.iloc[held_index])
            for block, n_features in counts.items():
                rows.append({"group": group, "fold": fold, "block": block,
                             "n_features": n_features})
            rows.append({"group": group, "fold": fold, "block": "TOTAL",
                         "n_features": int(counts.sum())})
            logger.info("%s fold %d: %d features; %d of %d held-out records infrequent",
                        group, fold, counts.sum(), n_infrequent, len(held_index))
            if fold == 1:
                fold1_names.append(names.assign(group=group))

    long = pd.DataFrame(rows)
    row_order = pd.MultiIndex.from_frame(long[["group", "block"]].drop_duplicates())
    counts_table = (long.pivot(index=["group", "block"], columns="fold", values="n_features")
                    .reindex(row_order)  # keep blocks in creation order, TOTAL last
                    .astype(int)
                    .add_prefix("fold_"))
    logger.info("Features per block and fold:\n%s", counts_table.to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    counts_table.to_csv(COUNTS_PATH)
    pd.concat(fold1_names)[["group", "feature", "pct_nonzero_fit"]].to_csv(NAMES_PATH, index=False)
    logger.info("Saved %s and %s", COUNTS_PATH.name, NAMES_PATH.name)


if __name__ == "__main__":
    main()
