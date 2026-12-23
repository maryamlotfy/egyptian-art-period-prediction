"""Task 6.1: label-permutation sanity check of the whole evaluation.

The labels are shuffled, so the features can no longer say anything about
them, and the complete evaluation (new folds, features, model, scores) is
repeated. A sound protocol must then fall to chance level, and the score
with the real labels must be far above all shuffled scores.

Three designs (:data:`DESIGNS`):

* ``records_grouped``: labels shuffled record by record, grouped folds.
* ``lots_grouped``: labels moved in blocks, so records of a lot still tend
  to share a label (as in the real data), grouped folds. The fairer null:
  real records of one lot are not independent of each other.
* ``lots_random``: the same block shuffle with random folds. Labels again
  have no relation to the objects, so any score above ``lots_grouped``
  comes only from recognising lots across the split (Task 6.2).

Output: ``outputs/evaluation/label_permutation_*.csv``. Run compare_splits.py
first (it provides the real score under random folds):
    .venv/bin/python label_permutation.py
"""

import logging
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from compare_splits import EVALUATION_DIR, RANDOM_SCORES_PATH
from config import RANDOM_SEED
from evaluation import (FOLD_SCORES_PATH, GROUP_COLUMN, TARGET_COLUMN, evaluate_model,
                        grouped_folds, load_training_records, random_folds)
from models import MODELS

PERMUTATION_SCORES_PATH: Path = EVALUATION_DIR / "label_permutation_scores.csv"
PERMUTATION_SUMMARY_PATH: Path = EVALUATION_DIR / "label_permutation_summary.csv"

# Model -> number of permutations, fixed before any score was seen. The
# smallest possible p-value is 1 / (n + 1): 0.01 for 99, 0.05 for 19. The
# random forest is slower, so it gets fewer.
N_PERMUTATIONS: dict[str, int] = {"linear_svm": 99, "random_forest": 19}
N_JOBS: int = 8

logger = logging.getLogger(__name__)


def shuffle_records(train: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """The labels in random order: every link between a record and its label is broken."""
    return rng.permutation(train[TARGET_COLUMN].to_numpy())


def shuffle_lots(train: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Labels moved in blocks, so that lots keep mostly uniform labels.

    The labels are listed lot by lot, and this list is handed out to the
    records with the lots in a new random order. Class sizes stay exactly
    the same. Lots differ in size, so a block may spill into the next lot.
    """
    codes, lots = pd.factorize(train[GROUP_COLUMN])
    source = np.argsort(codes, kind="stable")
    new_position = rng.permutation(len(lots))
    target = np.argsort(new_position[codes], kind="stable")
    shuffled = np.empty(len(train), dtype=object)
    shuffled[target] = train[TARGET_COLUMN].to_numpy()[source]
    return shuffled


# Design -> (how labels are shuffled, how folds are made).
DESIGNS: dict[str, tuple[Callable, Callable]] = {
    "records_grouped": (shuffle_records, grouped_folds),
    "lots_grouped": (shuffle_lots, grouped_folds),
    "lots_random": (shuffle_lots, random_folds),
}


def single_core(name: str) -> Pipeline:
    """The model's pipeline on one core (the permutations already run in parallel)."""
    pipeline = MODELS[name]()
    if "n_jobs" in pipeline.named_steps["model"].get_params():
        pipeline.set_params(model__n_jobs=1)
    return pipeline


def permutation_score(name: str, design: str, number: int, train: pd.DataFrame) -> dict:
    """Mean fold scores of one model after one shuffle of the labels."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    shuffle, make_folds = DESIGNS[design]
    rng = np.random.default_rng([RANDOM_SEED, number])
    shuffled = train.assign(**{TARGET_COLUMN: shuffle(train, rng)})
    result = evaluate_model(name, lambda: single_core(name), shuffled, make_folds(shuffled))
    means = result.fold_scores[["macro_f1", "balanced_accuracy", "fit_macro_f1"]].mean()
    return {"model": name, "design": design, "permutation": number, **means.to_dict()}


def p_value(real: float, shuffled: pd.Series) -> float:
    """Share of scores at least as high as the real one, counting the real one itself."""
    return (1 + int((shuffled >= real).sum())) / (1 + len(shuffled))


def summarize_permutations(scores: pd.DataFrame, real: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Per model and design: the real Macro F1 against the shuffled scores."""
    rows = []
    for (name, design), part in scores.groupby(["model", "design"], sort=False):
        shuffled = part["macro_f1"]
        rows.append({"model": name, "design": design, "n_permutations": len(part),
                     "real_macro_f1": real[name, design], "shuffled_mean": shuffled.mean(),
                     "shuffled_std": shuffled.std(), "shuffled_max": shuffled.max(),
                     "p_value": p_value(real[name, design], shuffled),
                     "shuffled_fit_macro_f1": part["fit_macro_f1"].mean()})
    return pd.DataFrame(rows).round(4)


def real_scores() -> dict[tuple[str, str], float]:
    """Mean Macro F1 with the real labels, under the folds each design uses."""
    grouped = pd.read_csv(FOLD_SCORES_PATH).groupby("model")["macro_f1"].mean()
    random = pd.read_csv(RANDOM_SCORES_PATH).groupby("model")["macro_f1"].mean()
    return {(name, design): float((random if make_folds is random_folds else grouped)[name])
            for name in N_PERMUTATIONS for design, (_, make_folds) in DESIGNS.items()}


def main() -> None:
    """Run every permutation of every design and save scores and summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    real = real_scores()
    train = load_training_records()
    runs = [(name, design, number) for name, n in N_PERMUTATIONS.items()
            for design in DESIGNS for number in range(1, n + 1)]
    logger.info("%d shuffled evaluations", len(runs))
    scores = pd.DataFrame(Parallel(n_jobs=N_JOBS, verbose=1)(
        delayed(permutation_score)(*run, train) for run in runs))
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    scores.round(4).to_csv(PERMUTATION_SCORES_PATH, index=False)
    summary = summarize_permutations(scores, real)
    summary.to_csv(PERMUTATION_SUMMARY_PATH, index=False)
    logger.info("Label permutation:\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
