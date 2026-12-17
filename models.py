"""Phase 5: the classification models, each as an unfitted Pipeline factory.

Every factory returns a new ``Pipeline`` whose first step is the Task 4.9
main feature transformer (groups A-G) and whose last step is the model, so
the whole chain is fitted inside each training fold by
:func:`evaluation.evaluate_model`. Models are added to :data:`MODELS` one
task at a time (Task 5.1: majority-class baseline).

Run from the project root (after run_03_clean.py):
    .venv/bin/python run_05_models.py
"""

import logging
from collections.abc import Callable

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from evaluation import (evaluate_model, grouped_folds, load_training_records,
                        save_fold_scores, save_result)
from features import main_feature_transformer

logger = logging.getLogger(__name__)


def majority_baseline() -> Pipeline:
    """Task 5.1: always predict the most frequent class of the fold's training part.

    ``DummyClassifier(strategy="most_frequent")`` ignores the features. They
    are still built, so that the baseline goes through exactly the same
    pipeline as the real models. On this dataset the majority class is
    New Kingdom in every fold, so every test record is predicted
    "New Kingdom".
    """
    return Pipeline([
        ("features", main_feature_transformer()),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])


# Model name -> factory. The name is used in every output file name.
MODELS: dict[str, Callable[[], Pipeline]] = {
    "majority_baseline": majority_baseline,
}


def main() -> None:
    """Evaluate every model of :data:`MODELS` on the grouped folds and save the results."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    folds = grouped_folds(train)
    logger.info("Training records: %d in %d folds", len(train), len(folds))

    results = []
    for name, make_pipeline in MODELS.items():
        result = evaluate_model(name, make_pipeline, train, folds)
        save_result(result)
        results.append(result)
    summary = save_fold_scores(results)
    logger.info("Model summary (mean and std over folds):\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
