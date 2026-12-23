"""Task 6.4: are the results stable when the lots are split differently?

The 5 grouped folds of Phases 5 and 6 come from one random split (seed 42).
This script repeats two evaluations with two more seeds, so that every model
has 3 x 5 = 15 test folds:

* every model with its fixed Phase 5 settings ("untuned");
* the nested grouped tuning of Task 6.3 ("tuned").

The seed changes the outer folds, the inner folds and the random numbers of
the models. Seeds 43 and 44 use ``evaluation.random_lot_folds``, because the
seed of StratifiedGroupKFold hardly changes the split. The seed-42 rows are read from the files of Tasks 5.x and 6.3.
A second check compares forests of 100 to 1,000 trees (promised in
Task 5.7).

Output: ``outputs/evaluation/seeds_*.csv`` and ``forest_trees_*.csv``.
Finished seeds are kept in ``seeds_fold_scores.csv``, so a stopped run
continues where it ended; delete that file to start again.

Run from the project root:
    .venv/bin/python repeat_seeds.py
"""

import logging
import warnings
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

from compare_splits import EVALUATION_DIR
from config import RANDOM_SEED
from evaluation import (FOLD_SCORES_PATH, ID_COLUMN, METRICS, TARGET_COLUMN, EvaluationResult,
                        evaluate_model, grouped_folds, load_training_records, score_predictions)
from models import RF_TREES
from tuning import (GRIDS, TUNED_SCORES_PATH, configured, evaluate_tuned, score_candidates,
                    select_settings)

SEEDS: tuple[int, ...] = (RANDOM_SEED, 43, 44)
FOREST_SIZES: tuple[int, ...] = (100, 250, RF_TREES, 1000)
N_JOBS: int = 8

SEED_SCORES_PATH: Path = EVALUATION_DIR / "seeds_fold_scores.csv"
SEED_SELECTED_PATH: Path = EVALUATION_DIR / "seeds_selected.csv"
SEED_OOF_PATH: Path = EVALUATION_DIR / "seeds_oof_untuned.csv"
SEED_SUMMARY_PATH: Path = EVALUATION_DIR / "seeds_summary.csv"
TREES_SCORES_PATH: Path = EVALUATION_DIR / "forest_trees_fold_scores.csv"
TREES_SUMMARY_PATH: Path = EVALUATION_DIR / "forest_trees_summary.csv"

SCORE_COLUMNS: list[str] = ["model", "version", "seed", "fold", *METRICS, "fit_macro_f1"]

logger = logging.getLogger(__name__)


def existing_scores() -> pd.DataFrame:
    """The seed-42 fold scores of Phase 5 (untuned) and Task 6.3 (tuned)."""
    parts = [pd.read_csv(path).assign(version=version, seed=RANDOM_SEED)
             for path, version in ((FOLD_SCORES_PATH, "untuned"), (TUNED_SCORES_PATH, "tuned"))]
    scores = pd.concat(parts, ignore_index=True)
    return scores.loc[scores["model"].isin(GRIDS), SCORE_COLUMNS]


def _evaluate_untuned(name: str, train: pd.DataFrame, folds, seed: int) -> EvaluationResult:
    """One model with its Phase 5 settings on the folds of one seed."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    return evaluate_model(name, lambda: configured(name, {}, seed), train, folds)


def run_seed(seed: int, train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Untuned and tuned evaluation of every model on the folds of one seed.

    Returns:
        The fold scores, the chosen settings, and one row per record with
        every untuned model's out-of-fold prediction.
    """
    folds = grouped_folds(train, seed)
    selected = select_settings(score_candidates(list(GRIDS), train, folds, seed))
    names = sorted(GRIDS, key=lambda name: name != "rbf_svm")  # slowest first
    results = Parallel(n_jobs=N_JOBS, batch_size=1)(
        [delayed(_evaluate_untuned)(name, train, folds, seed) for name in names]
        + [delayed(evaluate_tuned)(name, selected, train, folds, seed) for name in names])
    versions = ["untuned"] * len(names) + ["tuned"] * len(names)
    scores = pd.concat([result.fold_scores.assign(version=version, seed=seed)
                        for result, version in zip(results, versions)], ignore_index=True)
    oof = results[0].oof[[ID_COLUMN, "fold", "true"]].assign(seed=seed)
    for name, result in zip(names, results):
        if not result.oof[ID_COLUMN].equals(oof[ID_COLUMN]):
            raise ValueError("The models' predictions are not in the same record order")
        oof[name] = result.oof["predicted"]
    return scores[SCORE_COLUMNS].round(4), selected.assign(seed=seed), oof


def append_rows(rows: pd.DataFrame, path: Path) -> None:
    """Add rows to a CSV file, creating it if needed."""
    if path.is_file():
        rows = pd.concat([pd.read_csv(path), rows], ignore_index=True)
    rows.to_csv(path, index=False)


def summarize_seeds(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per model and version, best Macro F1 first.

    ``macro_f1_seed<seed>`` is the mean of that seed's 5 folds, ``rank_...``
    its rank among the models of the same version; ``macro_f1_fold_std`` is
    the standard deviation over all test folds of all seeds.
    """
    keys = ["version", "model"]
    by_seed = scores.groupby([*keys, "seed"])["macro_f1"].mean().unstack("seed")
    ranks = by_seed.groupby(level="version").rank(ascending=False, method="min").astype(int)
    table = scores.groupby(keys)[[*METRICS, "fit_macro_f1"]].mean().add_suffix("_mean")
    table["macro_f1_fold_std"] = scores.groupby(keys)["macro_f1"].std()
    table = table.join(by_seed.add_prefix("macro_f1_seed")).join(ranks.add_prefix("rank_seed"))
    return (table.round(4).reset_index()
            .sort_values(["version", "macro_f1_mean"], ascending=[False, False],
                         ignore_index=True))


def _forest_fold(trees: int, seed: int, fold: int, fit: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Score a forest with the given number of trees on one test fold."""
    pipeline = configured("random_forest", {"model__n_estimators": trees}, seed)
    predicted = pipeline.fit(fit, fit[TARGET_COLUMN]).predict(test)
    return {"trees": trees, "seed": seed, "fold": fold,
            **score_predictions(test[TARGET_COLUMN], predicted)}


def compare_forest_sizes(train: pd.DataFrame) -> pd.DataFrame:
    """Fold scores of every forest size in :data:`FOREST_SIZES` on all seeds."""
    folds = {seed: grouped_folds(train, seed) for seed in SEEDS}
    tasks = [(trees, seed, fold, fit, test) for trees in sorted(FOREST_SIZES, reverse=True)
             for seed in SEEDS for fold, (fit, test) in enumerate(folds[seed], start=1)]
    rows = Parallel(n_jobs=N_JOBS, batch_size=1)(
        delayed(_forest_fold)(trees, seed, fold, train.iloc[fit], train.iloc[test])
        for trees, seed, fold, fit, test in tasks)
    return pd.DataFrame(rows).sort_values(["trees", "seed", "fold"], ignore_index=True).round(4)


def main() -> None:
    """Run the missing seeds, summarize all three, and compare forest sizes."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    done = set(pd.read_csv(SEED_SCORES_PATH)["seed"]) if SEED_SCORES_PATH.is_file() else set()
    for seed in SEEDS[1:]:
        if seed in done:
            logger.info("Seed %d is already in %s", seed, SEED_SCORES_PATH.name)
            continue
        scores, selected, oof = run_seed(seed, train)
        append_rows(selected, SEED_SELECTED_PATH)
        append_rows(oof, SEED_OOF_PATH)
        append_rows(scores, SEED_SCORES_PATH)  # last: marks the seed as finished
        logger.info("Seed %d finished", seed)
    scores = pd.concat([existing_scores(), pd.read_csv(SEED_SCORES_PATH)], ignore_index=True)
    summary = summarize_seeds(scores)
    summary.to_csv(SEED_SUMMARY_PATH, index=False)
    logger.info("Three seeds:\n%s", summary.to_string(index=False))

    trees = compare_forest_sizes(train)
    trees.to_csv(TREES_SCORES_PATH, index=False)
    trees_summary = trees.groupby("trees")[list(METRICS)].agg(["mean", "std"]).round(4)
    trees_summary.columns = ["_".join(column) for column in trees_summary.columns]
    trees_summary.to_csv(TREES_SUMMARY_PATH)
    logger.info("Forest sizes:\n%s", trees_summary.to_string())


if __name__ == "__main__":
    main()
