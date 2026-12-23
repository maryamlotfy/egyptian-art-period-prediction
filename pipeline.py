"""Shared helper for the numbered ``run_NN_*.py`` pipeline scripts.

Project structure decision (2026-12-15, student chose the "hybrid" option):
the reusable code stays in the existing modules (``features.py``,
``build_clean_dataset.py``, ...), and a few thin, numbered scripts show the
order in which the pipeline must be run, as the Technical Plan asks::

    run_01_subset.py    raw MetObjects.csv -> Egyptian subset
    run_02_labels.py    Phase 2: period mapping and labelled dataset
    run_03_clean.py     Phase 3: cleaned dataset and missing-data analysis
    run_04_features.py  Phase 4: feature counts on the cross-validation folds
    run_05_models.py    Phase 5: models evaluated on the same folds
    run_06_evaluation.py  Phase 6: protocol checks and tuning
    run_07_interpretation.py  Phase 7: errors, lot effects, feature importance

The run scripts contain no data logic of their own: each one only lists the
existing ``main()`` functions of its stage and passes them to ``run_steps``.
Their names start with ``run_`` because a Python module name cannot start
with a digit (``import 04_features`` is a syntax error).
"""

import logging
import time
from typing import Callable, Sequence

logger = logging.getLogger(__name__)

# One pipeline step: a short description and the function that performs it.
Step = tuple[str, Callable[[], None]]


def run_steps(stage: str, steps: Sequence[Step]) -> None:
    """Run the steps of one pipeline stage in order, logging each one.

    A failing step stops the stage immediately (its exception, or the
    ``SystemExit`` a builder raises when validation fails, is not caught), so
    a later step never runs on missing or invalid input.

    Args:
        stage: Name of the stage, used only in log messages.
        steps: ``(description, function)`` pairs, run in the given order.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    stage_start = time.perf_counter()
    for number, (description, step) in enumerate(steps, start=1):
        logger.info("=== %s, step %d/%d: %s", stage, number, len(steps), description)
        step_start = time.perf_counter()
        step()
        logger.info("=== %s, step %d done in %.1f s",
                    stage, number, time.perf_counter() - step_start)
    logger.info("=== %s finished: %d steps in %.1f s",
                stage, len(steps), time.perf_counter() - stage_start)
