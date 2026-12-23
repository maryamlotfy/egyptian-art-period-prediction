"""Phase 7: the 15 fold models of the final model, saved for the error analysis.

Phase 7 studies predictions for objects whose accession lot the model has not
seen. The final model of Task 6.7 has seen every lot, so it cannot be used.
This script fits the tuned RBF SVM again on each fold's training part (3
splits x 5 folds, with the setting tuned inside that fold in Tasks 6.3 and
6.4) and saves the fitted pipelines. It stops if a model does not give exactly
the out-of-fold predictions saved in Task 6.7.

Input: ``tuning_selected.csv``, ``seeds_selected.csv`` and
``final_oof_predictions.csv`` in ``outputs/evaluation/``. Output:
``outputs/models/fold_models/*.joblib`` (not in Git; rerun this script).

Run from the project root:
    .venv/bin/python fold_models.py
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline

from config import OUTPUT_DIR, RANDOM_SEED
from evaluation import (ID_COLUMN, MODELS_DIR, TARGET_COLUMN, grouped_folds,
                        load_training_records)
from final_model import FINAL_MODEL, OOF_PATH
from repeat_seeds import SEED_SELECTED_PATH, SEEDS
from tuning import SELECTED_PATH, configured

FOLD_MODELS_DIR: Path = MODELS_DIR / "fold_models"
INTERPRETATION_DIR: Path = OUTPUT_DIR / "interpretation"
N_JOBS: int = 8

logger = logging.getLogger(__name__)


def model_path(seed: int, fold: int) -> Path:
    """Where the pipeline of one split and fold is saved."""
    return FOLD_MODELS_DIR / f"{FINAL_MODEL}_split{seed}_fold{fold}.joblib"


def load_fold_model(seed: int, fold: int) -> Pipeline:
    """The fitted pipeline of one split and fold (made by this script)."""
    return joblib.load(model_path(seed, fold))


def chosen_settings() -> dict[tuple[int, int], dict]:
    """``(split, fold) -> setting`` chosen by the inner folds of Tasks 6.3 and 6.4."""
    selected = pd.concat([pd.read_csv(SELECTED_PATH).assign(seed=RANDOM_SEED),
                          pd.read_csv(SEED_SELECTED_PATH)], ignore_index=True)
    selected = selected[selected["model"] == FINAL_MODEL]
    return {(row.seed, row.outer_fold): json.loads(row.setting) for row in selected.itertuples()}


def check_predictions(ids: pd.Series, predicted: np.ndarray, saved: pd.DataFrame) -> None:
    """Compare a fold model's predictions with the saved ones.

    Raises:
        ValueError: If a record is missing or has another prediction.
    """
    expected = saved.set_index(ID_COLUMN)["predicted"]
    if set(ids) != set(expected.index) or (expected.loc[ids].to_numpy() != predicted).any():
        raise ValueError("The fold model does not reproduce the predictions of Task 6.7")


def _fit_and_save(seed: int, fold: int, setting: dict, train: pd.DataFrame, fit: np.ndarray,
                  test: np.ndarray, saved: pd.DataFrame) -> None:
    """Fit, check and save one fold model (runs in a worker process)."""
    fit_records, test_records = train.iloc[fit], train.iloc[test]
    pipeline = configured(FINAL_MODEL, setting, seed).fit(fit_records, fit_records[TARGET_COLUMN])
    check_predictions(test_records[ID_COLUMN], pipeline.predict(test_records), saved)
    joblib.dump(pipeline, model_path(seed, fold), compress=3)


def main() -> None:
    """Fit, check and save the 15 fold models."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    saved = pd.read_csv(OOF_PATH)
    settings = chosen_settings()
    FOLD_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(seed, fold, settings[seed, fold], train, fit, test,
              saved[(saved["seed"] == seed) & (saved["fold"] == fold)])
             for seed in SEEDS for fold, (fit, test) in enumerate(grouped_folds(train, seed), 1)]
    Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(_fit_and_save)(*task) for task in tasks)
    logger.info("%d fold models reproduce the Task 6.7 predictions; saved in %s",
                len(tasks), FOLD_MODELS_DIR.name)


if __name__ == "__main__":
    main()
