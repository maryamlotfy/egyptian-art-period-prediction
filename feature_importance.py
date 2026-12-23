"""Task 7.3: permutation importance of the final model's features.

For each of the 15 fold models, the values of one block of features are
shuffled between the test records and the drop of Macro F1 is measured. The
model is not fitted again. A block is what one source gives, e.g. the find
regions or the words of the title; blocks are shuffled as a whole, because
shuffling one 0/1 column of a set would create impossible records. The seven
feature groups A-G are shuffled as a whole too.

Difference from the ablation of Task 6.5: there the model could learn to use
the remaining features instead; here it cannot. Importance therefore says what
the fitted model *relies on*, the ablation what is *not replaceable*. Blocks
that repeat each other (object type and title words) share their importance,
so each looks weaker than the information it carries.

Input: the models of fold_models.py. Output:
``outputs/interpretation/importance_*.csv``.

Run from the project root:
    .venv/bin/python feature_importance.py
"""

import logging
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

from config import RANDOM_SEED
from evaluation import TARGET_COLUMN, grouped_folds, load_training_records
from feature_experiments import CLASS_PREFIX, CLEAR_FOLDS
from fold_models import INTERPRETATION_DIR, N_JOBS, load_fold_model
from period_mapping import CLASSES
from repeat_seeds import SEEDS

FOLD_PATH: Path = INTERPRETATION_DIR / "importance_folds.csv"
SUMMARY_PATH: Path = INTERPRETATION_DIR / "importance_summary.csv"
CLASS_PATH: Path = INTERPRETATION_DIR / "importance_per_class.csv"

# Shuffles per block and fold; their mean is the fold's value (15 folds).
N_REPEATS: int = 5
# Records predicted at once by :func:`fast_predict`; limits memory only.
CHUNK_SIZE: int = 1000

logger = logging.getLogger(__name__)


def feature_blocks(names: Iterable[str]) -> dict[tuple[str, str], np.ndarray]:
    """Column positions of every group and every block inside a group.

    Feature names have the form ``<group>__<block>__<value>``. Keys are
    ``("group", "A_material")`` and ``("block", "A_material__contains")``. A
    group with a single block is listed only as a group.
    """
    parts = pd.Series(list(names)).str.split("__")
    groups, blocks = parts.str[0], parts.str[:2].str.join("__")
    result = {("group", name): np.flatnonzero(groups == name) for name in groups.unique()}
    for name in blocks.unique():
        positions = np.flatnonzero(blocks == name)
        if len(positions) < len(result["group", name.split("__")[0]]):
            result["block", name] = positions
    return result


def shuffle_columns(X: np.ndarray, columns: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A copy of ``X`` with the given columns moved together between the rows."""
    shuffled = X.copy()
    shuffled[:, columns] = X[np.ix_(rng.permutation(len(X)), columns)]
    return shuffled


def class_scores(truth: pd.Series, predicted: np.ndarray) -> np.ndarray:
    """F1 of every period; their mean is Macro F1."""
    return f1_score(truth, predicted, labels=list(CLASSES), average=None, zero_division=0)


def fast_predict(model: SVC, X: np.ndarray) -> np.ndarray:
    """The predictions of a fitted RBF ``SVC``, computed with matrix products.

    The same formula as ``model.predict``: for every pair of classes, a weighted
    sum of the kernel with the support vectors plus an intercept decides which
    class gets a vote, and most votes win (ties: the first class). scikit-learn
    computes the kernel one record at a time, which takes several times longer.
    """
    ends = np.cumsum(model.n_support_)
    parts = [slice(end - size, end) for end, size in zip(ends, model.n_support_)]
    pairs = list(combinations(range(len(model.classes_)), 2))
    votes = np.zeros((len(X), len(model.classes_)), dtype=int)
    for start in range(0, len(X), CHUNK_SIZE):
        rows = slice(start, start + CHUNK_SIZE)
        kernel = rbf_kernel(X[rows], model.support_vectors_, gamma=model._gamma)
        # sums[i][:, k]: class i's support vectors, weighted for its k-th opponent.
        sums = [kernel[:, part] @ model.dual_coef_[:, part].T for part in parts]
        for number, (i, j) in enumerate(pairs):
            score = sums[i][:, j - 1] + sums[j][:, i] + model.intercept_[number]
            votes[rows, i] += score > 0
            votes[rows, j] += score <= 0
    return model.classes_[votes.argmax(axis=1)]


def _fold_importance(seed: int, fold: int, test: pd.DataFrame) -> list[dict]:
    """Drop of every F1 after shuffling each block (runs in a worker process)."""
    pipeline = load_fold_model(seed, fold)
    names = pipeline.named_steps["features"].get_feature_names_out()
    X = np.asarray(pipeline[:-1].transform(test), dtype=float)
    model, truth = pipeline.named_steps["model"], test[TARGET_COLUMN]
    predicted = fast_predict(model, X)
    if (predicted != model.predict(X)).any():
        raise ValueError(f"fast_predict differs from scikit-learn (split {seed}, fold {fold})")
    real = class_scores(truth, predicted)
    rng = np.random.default_rng([RANDOM_SEED, seed, fold])
    rows = []
    for (level, name), columns in feature_blocks(names).items():
        shuffled = np.mean([
            class_scores(truth, fast_predict(model, shuffle_columns(X, columns, rng)))
            for _ in range(N_REPEATS)], axis=0)
        drop = real - shuffled
        rows.append({"level": level, "name": name, "seed": seed, "fold": fold,
                     "n_features": len(columns), "macro_f1": real.mean(), "drop": drop.mean(),
                     **{f"{CLASS_PREFIX}{label}": value for label, value in zip(CLASSES, drop)}})
    return rows


def summarize_importance(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean drop per group and block, largest first.

    ``clear`` is the rule of Task 6.5: a positive mean drop in every split and
    in at least :data:`CLEAR_FOLDS` of the 15 folds.
    """
    rows = []
    for (level, name), part in folds.groupby(["level", "name"], sort=False):
        positive = int((part["drop"] > 0).sum())
        every_split = bool((part.groupby("seed")["drop"].mean() > 0).all())
        rows.append({"level": level, "name": name, "n_features": part["n_features"].mean(),
                     "drop": part["drop"].mean(), "drop_std": part["drop"].std(),
                     "folds_positive": positive,
                     "clear": every_split and positive >= CLEAR_FOLDS})
    table = pd.DataFrame(rows).round(4)
    return table.sort_values(["level", "drop"], ascending=[False, False], ignore_index=True)


def main() -> None:
    """Measure every fold, then write the fold, summary and per-period tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    rows = Parallel(n_jobs=N_JOBS, batch_size=1, verbose=10)(
        delayed(_fold_importance)(seed, fold, train.iloc[test])
        for seed in SEEDS for fold, (_, test) in enumerate(grouped_folds(train, seed), 1))
    folds = pd.DataFrame([row for part in rows for row in part])
    INTERPRETATION_DIR.mkdir(parents=True, exist_ok=True)
    folds.round(6).to_csv(FOLD_PATH, index=False)
    summary = summarize_importance(folds)
    summary.to_csv(SUMMARY_PATH, index=False)
    logger.info("Drop of Macro F1:\n%s", summary.to_string(index=False))
    columns = [column for column in folds if column.startswith(CLASS_PREFIX)]
    per_class = folds[folds["level"] == "group"].groupby("name")[columns].mean()
    per_class.columns = per_class.columns.str.removeprefix(CLASS_PREFIX)
    per_class.round(4).to_csv(CLASS_PATH)
    logger.info("Drop of F1 per period:\n%s", per_class.round(3).T.to_string())


if __name__ == "__main__":
    main()
