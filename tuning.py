"""Task 6.3: hyperparameter tuning with nested grouped cross-validation.

For each of the 5 outer folds (the folds of Phase 5):

1. the outer training part is split into 3 inner folds, again by lot;
2. every candidate setting of a model is scored on the inner folds;
3. the setting with the highest mean inner Macro F1 is chosen;
4. a new model with that setting is fitted on the whole outer training part
   and scored once on the outer test part.

The outer test part is never used to choose a setting, so the final scores
are not inflated by the choice. The candidates (:data:`GRIDS`) and the
selection rule were fixed before any score was seen.

The untuned scores are read from ``outputs/models/fold_scores.csv``
(run_05_models.py). Output: ``outputs/evaluation/tuning_*.csv`` and the
tuned models' predictions in ``outputs/evaluation/tuned/``.

Run from the project root (about half an hour on 10 cores):
    .venv/bin/python tuning.py
"""

import json
import logging
import warnings
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from config import RANDOM_SEED
from compare_splits import EVALUATION_DIR
from evaluation import (FOLD_SCORES_PATH, GROUP_COLUMN, METRICS, TARGET_COLUMN, EvaluationResult,
                        evaluate_model, grouped_folds, load_training_records, save_result,
                        score_predictions)
from label_permutation import single_core
from models import DESCRIBERS

INNER_SCORES_PATH: Path = EVALUATION_DIR / "tuning_inner_scores.csv"
SELECTED_PATH: Path = EVALUATION_DIR / "tuning_selected.csv"
TUNED_SCORES_PATH: Path = EVALUATION_DIR / "tuning_fold_scores.csv"
COMPARISON_PATH: Path = EVALUATION_DIR / "tuning_comparison.csv"
TUNED_DIR: Path = EVALUATION_DIR / "tuned"

# 3 rather than 5 inner folds: the smallest inner test part then has 35
# Prehistoric records instead of 6.
N_INNER_FOLDS: int = 3
# Model fits running at the same time (one core each).
N_JOBS: int = 8

Setting = dict[str, object]
Folds = list[tuple[np.ndarray, np.ndarray]]

logger = logging.getLogger(__name__)


def grid(**values: Sequence) -> list[Setting]:
    """All combinations of the given values, as pipeline parameters.

    Example: ``grid(model__C=[1, 10])`` gives
    ``[{"model__C": 1}, {"model__C": 10}]``.
    """
    return [dict(zip(values, combination)) for combination in product(*values.values())]


# Candidate settings per model. Each grid contains the untuned Phase 5
# setting. Values are listed from the simplest (most regularized) to the most
# flexible model, because a tie is won by the first candidate.
GRIDS: dict[str, list[Setting]] = {
    "decision_tree": grid(model__max_depth=[10, 20, None], model__min_samples_leaf=[20, 5, 1]),
    "naive_bayes": grid(model__alpha=[10.0, 1.0, 0.1, 0.01], bin_numeric__n_bins=[5, 10]),
    "knn": grid(model__n_neighbors=[75, 35, 15, 5]),
    "knn_balanced": grid(model__n_neighbors=[75, 35, 15, 5]),
    "linear_svm": grid(model__C=[0.01, 0.1, 1.0, 10.0]),
    "rbf_svm": grid(model__C=[0.1, 1.0, 10.0], model__gamma=[0.02, "scale", 0.3]),
    "random_forest": grid(model__min_samples_leaf=[10, 3, 1], model__max_features=["sqrt", 0.1]),
    "neural_network": grid(model__hidden_layer_sizes=[(100,), (100, 50)],
                           model__alpha=[1.0, 0.0001], model__max_iter=[50, 200]),
}


def configured(name: str, setting: Setting, seed: int = RANDOM_SEED) -> Pipeline:
    """A new unfitted pipeline of the named model with the given setting, on one core.

    ``seed`` is given to models that use random numbers (e.g. the forest).
    """
    pipeline = single_core(name).set_params(**setting)
    if "random_state" in pipeline.named_steps["model"].get_params():
        pipeline.set_params(model__random_state=seed)
    return pipeline


def is_default(name: str, setting: Setting) -> bool:
    """Whether the setting is the untuned one of Phase 5."""
    params = single_core(name).get_params()
    return all(params[key] == value for key, value in setting.items())


def inner_folds(train: pd.DataFrame, fit_index: np.ndarray, seed: int = RANDOM_SEED) -> Folds:
    """Split one outer training part into inner folds by lot.

    Args:
        train: All training records.
        fit_index: Row positions of the outer training part.
        seed: Decides which lots go to which inner fold.

    Returns:
        ``N_INNER_FOLDS`` pairs of row positions **in ``train``**; none of
        them is in the outer test part.
    """
    outer_fit = train.iloc[fit_index]
    splitter = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True,
                                    random_state=seed)
    return [(fit_index[fit], fit_index[test]) for fit, test in
            splitter.split(outer_fit, outer_fit[TARGET_COLUMN], groups=outer_fit[GROUP_COLUMN])]


def _inner_score(name: str, candidate: int, outer: int, inner: int, fit_records: pd.DataFrame,
                 test_records: pd.DataFrame, seed: int) -> dict:
    """Fit one candidate on one inner fold and score it (runs in a worker process)."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # 50 epochs is a candidate
    setting = GRIDS[name][candidate]
    pipeline = configured(name, setting, seed).fit(fit_records, fit_records[TARGET_COLUMN])
    scores = score_predictions(test_records[TARGET_COLUMN], pipeline.predict(test_records))
    return {"model": name, "outer_fold": outer, "inner_fold": inner, "candidate": candidate,
            "setting": json.dumps(setting), **scores}


def score_candidates(names: Sequence[str], train: pd.DataFrame, outer_folds: Folds,
                     seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Scores of every candidate of the named models on all inner folds of all outer folds."""
    tasks = [(name, candidate, outer, inner, fit, test)
             for outer, (outer_fit, _) in enumerate(outer_folds, start=1)
             for inner, (fit, test) in enumerate(inner_folds(train, outer_fit, seed), start=1)
             for name in names for candidate in range(len(GRIDS[name]))]
    # Slowest model first, so that no long fit is left alone at the end.
    tasks.sort(key=lambda task: task[0] != "rbf_svm")
    rows = Parallel(n_jobs=N_JOBS, batch_size=1, verbose=1)(
        delayed(_inner_score)(name, candidate, outer, inner, train.iloc[fit], train.iloc[test],
                              seed)
        for name, candidate, outer, inner, fit, test in tasks)
    order = ["model", "outer_fold", "candidate", "inner_fold"]
    return pd.DataFrame(rows).sort_values(order, ignore_index=True)


def select_settings(inner_scores: pd.DataFrame) -> pd.DataFrame:
    """The candidate with the highest mean inner Macro F1, per model and outer fold.

    Ties go to the candidate listed first in :data:`GRIDS` (the simplest).
    """
    means = (inner_scores.groupby(["model", "outer_fold", "candidate", "setting"], as_index=False)
             ["macro_f1"].mean().rename(columns={"macro_f1": "inner_macro_f1"}))
    means["inner_macro_f1"] = means["inner_macro_f1"].round(6)  # so equal scores really tie
    best = means.sort_values(["inner_macro_f1", "candidate"], ascending=[False, True])
    best = best.drop_duplicates(["model", "outer_fold"])
    best = best.sort_values(["model", "outer_fold"], ignore_index=True)
    best["is_default"] = [is_default(name, GRIDS[name][candidate])
                          for name, candidate in zip(best["model"], best["candidate"])]
    return best


def evaluate_tuned(name: str, selected: pd.DataFrame, train: pd.DataFrame,
                   outer_folds: Folds, seed: int = RANDOM_SEED) -> EvaluationResult:
    """Score one model on the outer folds, each with the setting chosen for that fold."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    chosen = selected[selected["model"] == name].set_index("outer_fold")["candidate"]
    # evaluate_model builds one pipeline per fold, in fold order.
    pipelines = iter([configured(name, GRIDS[name][chosen[fold]], seed)
                      for fold in range(1, len(outer_folds) + 1)])
    return evaluate_model(name, lambda: next(pipelines), train, outer_folds, DESCRIBERS.get(name))


def compare_tuning(untuned: pd.DataFrame, tuned: pd.DataFrame) -> pd.DataFrame:
    """Per model: untuned and tuned means, and the paired difference over the folds."""
    keys = ["model", "fold"]
    both = tuned.merge(untuned, on=keys, suffixes=("_tuned", "_untuned"), validate="one_to_one")
    if len(both) != len(tuned):
        raise ValueError("Every tuned fold score needs an untuned one")
    rows = []
    for name, scores in both.groupby("model", sort=False):
        row = {"model": name}
        for metric in METRICS:
            before, after = scores[f"{metric}_untuned"], scores[f"{metric}_tuned"]
            row |= {f"{metric}_untuned": before.mean(), f"{metric}_tuned": after.mean(),
                    f"{metric}_difference": (after - before).mean()}
        difference = scores["macro_f1_tuned"] - scores["macro_f1_untuned"]
        row |= {"macro_f1_tuned_std": scores["macro_f1_tuned"].std(),
                "folds_better": int((difference > 0).sum()),
                "folds_worse": int((difference < 0).sum()),
                "fit_macro_f1_untuned": scores["fit_macro_f1_untuned"].mean(),
                "fit_macro_f1_tuned": scores["fit_macro_f1_tuned"].mean()}
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def main() -> None:
    """Tune every model, score the chosen settings and compare them with Phase 5."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    outer_folds = grouped_folds(train)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    inner_scores = score_candidates(list(GRIDS), train, outer_folds)
    inner_scores.round(6).to_csv(INNER_SCORES_PATH, index=False)
    selected = select_settings(inner_scores)
    selected.to_csv(SELECTED_PATH, index=False)
    logger.info("Chosen settings:\n%s", selected.to_string(index=False))

    results = Parallel(n_jobs=N_JOBS, batch_size=1)(
        delayed(evaluate_tuned)(name, selected, train, outer_folds) for name in GRIDS)
    for result in results:
        save_result(result, TUNED_DIR)
    tuned = pd.concat([result.fold_scores for result in results], ignore_index=True).round(4)
    tuned.to_csv(TUNED_SCORES_PATH, index=False)
    comparison = compare_tuning(pd.read_csv(FOLD_SCORES_PATH), tuned)
    comparison.to_csv(COMPARISON_PATH, index=False)
    logger.info("Tuned against untuned:\n%s", comparison.to_string(index=False))


if __name__ == "__main__":
    main()
