"""Tasks 6.5 and 6.6: which information do the models use?

Every experiment changes only the features; models, settings (Phase 5) and
folds stay the same. All run on the 15 grouped test folds of three seeds.

* Task 6.5, ablation: leave one feature group out, use one group alone, use
  only the groups that describe the object and its find place (A-D), and
  separate a value from the fact that it is recorded.
* Task 6.6, excluded features: add the Locale name, the record metadata (F2)
  or the leakage probe (L). They measure lookup, documentation and leakage;
  none of them ever enters the main model.
* Task 6.6, find spots: is a test record easier if its Locale also occurs in
  the training part? Uses the saved predictions; nothing is fitted.

Output: ``outputs/evaluation/feature_*.csv`` and ``find_spot_*.csv``. Scores
are saved model by model, so a stopped run continues with the next model;
delete ``feature_fold_scores.csv`` to start again.

Run from the project root (after repeat_seeds.py):
    .venv/bin/python feature_experiments.py
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score

from compare_splits import EVALUATION_DIR
from config import RANDOM_SEED
from evaluation import (ID_COLUMN, MODELS_DIR, TARGET_COLUMN, grouped_folds,
                        load_training_records, score_predictions)
from features import (DIAGNOSTIC_GROUPS, FIND_CONTEXT_COLUMNS, LEAKAGE_PROBES, LOCALE_COLUMN,
                      MAIN_FEATURE_GROUPS, MIN_CATEGORY_COUNT, category_encoder, derived_column,
                      is_present, main_feature_transformer, size_transformer,
                      title_text_transformer)
from locale_kinds import locale_kinds
from period_mapping import CLASSES
from repeat_seeds import SEED_OOF_PATH, SEEDS, append_rows
from tuning import configured

EXPERIMENT_MODELS: tuple[str, ...] = ("linear_svm", "random_forest", "rbf_svm")
# The thresholds for rare values are varied for these models only (time).
SENSITIVITY_MODELS: tuple[str, ...] = ("linear_svm", "random_forest")
N_JOBS: int = 8
# A difference is called clear if it has the same sign in every seed and in
# at least this many of the 15 folds (fixed before the run).
CLEAR_FOLDS: int = 12
# Smallest class size on each side of the find-spot comparison.
MIN_FIND_SPOT_RECORDS: int = 20

FEATURE_SCORES_PATH: Path = EVALUATION_DIR / "feature_fold_scores.csv"
FEATURE_SUMMARY_PATH: Path = EVALUATION_DIR / "feature_summary.csv"
FEATURE_CLASS_PATH: Path = EVALUATION_DIR / "feature_class_f1.csv"
FIND_SPOT_PATH: Path = EVALUATION_DIR / "find_spot_recall.csv"

FULL = "full"
CLASS_PREFIX = "f1_"

Factory = Callable[[], ColumnTransformer]

logger = logging.getLogger(__name__)


def find_place_recorded_transformer() -> ColumnTransformer:
    """Only whether Region, Subregion and Locale are recorded, not their values."""
    return ColumnTransformer(
        [(column, derived_column(is_present, f"{column}_recorded"), [column])
         for column in FIND_CONTEXT_COLUMNS], sparse_threshold=0.0)


def size_only_transformer() -> ColumnTransformer:
    """Group C without its missing-size indicator (missing sizes still get the median)."""
    transformer = size_transformer()
    blocks = [block for block in transformer.transformers if block[0] != "size_missing"]
    return ColumnTransformer(blocks, sparse_threshold=0.0)


def locale_name_transformer() -> ColumnTransformer:
    """The name of the find place, one-hot; excluded from the main model (Task 4.4)."""
    return ColumnTransformer([("locale", category_encoder(MIN_CATEGORY_COUNT), [LOCALE_COLUMN])],
                             sparse_threshold=0.0)


@dataclass(frozen=True)
class Experiment:
    """One feature set: groups left out, and groups replaced or added."""

    task: str
    exclude: tuple[str, ...] = ()
    overrides: dict[str, Factory] = field(default_factory=dict)
    models: tuple[str, ...] = EXPERIMENT_MODELS

    def transformer(self) -> ColumnTransformer:
        """A new unfitted feature transformer of this experiment."""
        return main_feature_transformer(self.exclude, self.overrides)


def _min_count(count: int) -> dict[str, Factory]:
    """Groups A, B, D, E and G with another minimum number of records per value."""
    names = ("A_material", "B_object_type", "D_find_context", "E_acquisition", "G_title_text")
    return {name: partial(MAIN_FEATURE_GROUPS[name], min_count=count) for name in names}


def build_experiments() -> dict[str, Experiment]:
    """All experiments, by name; ``full`` is the main model they are compared with."""
    groups = tuple(MAIN_FEATURE_GROUPS)
    experiments = {FULL: Experiment("6.5")}
    experiments |= {f"without_{group}": Experiment("6.5", exclude=(group,)) for group in groups}
    experiments |= {f"only_{group}": Experiment(
        "6.5", exclude=tuple(other for other in groups if other != group)) for group in groups}
    experiments["only_A_to_D"] = Experiment(
        "6.5", exclude=("E_acquisition", "F_documentation", "G_title_text"))
    # Other steps of the ladder A-C, A-D, A-E (Task 8.3). No models: only
    # feature_ladder.py runs them, so the outputs of Task 6.5 stay as they are.
    experiments["only_A_to_C"] = Experiment("8.3", exclude=groups[3:], models=())
    experiments["only_A_to_E"] = Experiment("8.3", exclude=groups[5:], models=())
    experiments["D_recorded_only"] = Experiment(
        "6.5", overrides={"D_find_context": find_place_recorded_transformer})
    experiments["C_without_missing_flag"] = Experiment(
        "6.5", overrides={"C_size": size_only_transformer})
    for count in (10, 50):
        experiments[f"min_records_{count}"] = Experiment(
            "6.5", overrides=_min_count(count), models=SENSITIVITY_MODELS)
    for lots in (3, 10):
        experiments[f"min_title_lots_{lots}"] = Experiment(
            "6.5", overrides={"G_title_text": partial(title_text_transformer, min_groups=lots)},
            models=SENSITIVITY_MODELS)
    experiments["plus_locale_name"] = Experiment(
        "6.6", overrides={"X_locale_name": locale_name_transformer})
    experiments["plus_F2_record_metadata"] = Experiment("6.6", overrides=DIAGNOSTIC_GROUPS)
    experiments["plus_L_leakage_probe"] = Experiment("6.6", overrides=LEAKAGE_PROBES)
    return experiments


EXPERIMENTS: dict[str, Experiment] = build_experiments()


def _score_fold(model: str, name: str, seed: int, fold: int, fit: pd.DataFrame,
                test: pd.DataFrame) -> dict:
    """Fit one model with one feature set on one fold and score its test part."""
    experiment = EXPERIMENTS[name]
    pipeline = configured(model, {}, seed).set_params(features=experiment.transformer())
    predicted = pipeline.fit(fit, fit[TARGET_COLUMN]).predict(test)
    truth = test[TARGET_COLUMN]
    per_class = f1_score(truth, predicted, labels=list(CLASSES), average=None, zero_division=0)
    return {"model": model, "experiment": name, "task": experiment.task, "seed": seed,
            "fold": fold, "n_features": len(pipeline.named_steps["features"]
                                            .get_feature_names_out()),
            **score_predictions(truth, predicted),
            **{f"{CLASS_PREFIX}{label}": score for label, score in zip(CLASSES, per_class)}}


def run_model(model: str, train: pd.DataFrame, names: list[str] | None = None,
              seeds: tuple[int, ...] = SEEDS) -> pd.DataFrame:
    """Fold scores of one model for every experiment that includes it."""
    names = names or [name for name, e in EXPERIMENTS.items() if model in e.models]
    folds = {seed: grouped_folds(train, seed) for seed in seeds}
    tasks = [(name, seed, fold, fit, test) for name in names for seed in seeds
             for fold, (fit, test) in enumerate(folds[seed], start=1)]
    rows = Parallel(n_jobs=N_JOBS, batch_size=1, verbose=1)(
        delayed(_score_fold)(model, name, seed, fold, train.iloc[fit], train.iloc[test])
        for name, seed, fold, fit, test in tasks)
    return pd.DataFrame(rows).round(4)


def paired_differences(scores: pd.DataFrame, column: str = "macro_f1") -> pd.DataFrame:
    """Every experiment's scores with the difference from ``full`` on the same fold."""
    keys = ["model", "seed", "fold"]
    full = scores.loc[scores["experiment"] == FULL, [*keys, column]]
    merged = scores.merge(full, on=keys, suffixes=("", "_full"), validate="many_to_one")
    merged["difference"] = merged[column] - merged[f"{column}_full"]
    return merged


def summarize_experiments(scores: pd.DataFrame) -> pd.DataFrame:
    """Per model and experiment: mean scores and the paired difference from ``full``.

    ``clear`` follows the rule fixed before the run: the mean difference has
    the same sign in every seed, and at least :data:`CLEAR_FOLDS` folds have
    that sign.
    """
    rows = []
    paired = paired_differences(scores)
    for (model, name), part in paired.groupby(["model", "experiment"], sort=False):
        difference = part["difference"]
        seed_means = part.groupby("seed")["difference"].mean()
        same_sign = bool((seed_means > 0).all() or (seed_means < 0).all())
        lower, higher = int((difference < 0).sum()), int((difference > 0).sum())
        agreeing = lower if difference.mean() < 0 else higher
        rows.append({"task": part["task"].iloc[0], "model": model, "experiment": name,
                     "n_features": part["n_features"].mean(),
                     "macro_f1": part["macro_f1"].mean(), "macro_f1_std": part["macro_f1"].std(),
                     "balanced_accuracy": part["balanced_accuracy"].mean(),
                     "accuracy": part["accuracy"].mean(), "difference": difference.mean(),
                     "folds_lower": lower, "folds_higher": higher,
                     "clear": same_sign and agreeing >= CLEAR_FOLDS})
    return pd.DataFrame(rows).round(4)


def class_differences(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean F1 per class, long format, with the difference from ``full``."""
    columns = [column for column in scores if column.startswith(CLASS_PREFIX)]
    means = scores.groupby(["model", "experiment"], sort=False)[columns].mean()
    full = means.xs(FULL, level="experiment")
    long = means.melt(ignore_index=False, var_name="class_label", value_name="f1").reset_index()
    long["class_label"] = long["class_label"].str.removeprefix(CLASS_PREFIX)
    long["difference"] = [row.f1 - full.loc[row.model, f"{CLASS_PREFIX}{row.class_label}"]
                          for row in long.itertuples()]
    return long.round(4)


def load_untuned_predictions() -> pd.DataFrame:
    """Out-of-fold predictions of the experiment models for all three seeds, wide."""
    first = None
    for model in EXPERIMENT_MODELS:
        oof = pd.read_csv(MODELS_DIR / f"oof_predictions_{model}.csv")
        oof = oof.rename(columns={"predicted": model})
        first = oof if first is None else first.merge(oof[[ID_COLUMN, model]], on=ID_COLUMN,
                                                      validate="one_to_one")
    columns = [ID_COLUMN, "seed", "fold", "true", *EXPERIMENT_MODELS]
    others = pd.read_csv(SEED_OOF_PATH)
    return pd.concat([first.assign(seed=RANDOM_SEED)[columns], others[columns]],
                     ignore_index=True)


def find_spot_status(predictions: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    """Per test record: is its Locale ``seen`` in the training part, ``new`` or ``unknown``?

    With whole lots in one fold, a Locale is seen only if objects from
    another lot (e.g. another excavation season) come from the same place.
    Placeholders such as "various" count as unknown.
    """
    locales = train.set_index(ID_COLUMN)[LOCALE_COLUMN]
    locales = locales.where(locale_kinds(locales).notna())
    status = pd.Series("unknown", index=predictions.index)
    for _, part in predictions.groupby("seed"):
        locale = part[ID_COLUMN].map(locales)
        for fold in part["fold"].unique():
            test = part["fold"] == fold
            seen = locale[test].isin(set(locale[~test].dropna()))
            known = locale[test].notna()
            status.loc[seen.index[known & seen]] = "seen"
            status.loc[seen.index[known & ~seen]] = "new"
    return status


def find_spot_recall(predictions: pd.DataFrame, status: pd.Series) -> pd.DataFrame:
    """Recall per model, class and find-spot status, pooled over the seeds.

    Seen and new find spots hold different periods, so the comparison is made
    within each class. The row ``ALL (class mean)`` averages the classes with
    at least :data:`MIN_FIND_SPOT_RECORDS` records in ``seen`` and ``new``.
    """
    data = predictions.assign(status=status)
    counts = data.groupby(["true", "status"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["seen", "new", "unknown"], fill_value=0)
    comparable = counts.index[(counts[["seen", "new"]] >= MIN_FIND_SPOT_RECORDS).all(axis=1)]
    rows = []
    for model in EXPERIMENT_MODELS:
        correct = data[model] == data["true"]
        recall = correct.groupby([data["true"], data["status"]]).mean().unstack()
        recall = recall.reindex(index=counts.index, columns=counts.columns)
        for label in counts.index:
            rows.append({"model": model, "class_label": label,
                         "comparable": label in comparable,
                         **counts.loc[label].add_prefix("n_"),
                         **recall.loc[label].add_prefix("recall_")})
        rows.append({"model": model, "class_label": "ALL (class mean)", "comparable": True,
                     **counts.loc[comparable].sum().add_prefix("n_"),
                     **recall.loc[comparable].mean().add_prefix("recall_")})
    table = pd.DataFrame(rows)
    table["seen_minus_new"] = table["recall_seen"] - table["recall_new"]
    return table.round(4)


def main() -> None:
    """Run the experiments that are not done yet and write all summaries."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    done = (set(pd.read_csv(FEATURE_SCORES_PATH)["model"])
            if FEATURE_SCORES_PATH.is_file() else set())
    for model in EXPERIMENT_MODELS:
        if model in done:
            logger.info("%s is already in %s", model, FEATURE_SCORES_PATH.name)
            continue
        append_rows(run_model(model, train), FEATURE_SCORES_PATH)
        logger.info("%s finished", model)
    scores = pd.read_csv(FEATURE_SCORES_PATH)
    summary = summarize_experiments(scores)
    summary.to_csv(FEATURE_SUMMARY_PATH, index=False)
    class_differences(scores).to_csv(FEATURE_CLASS_PATH, index=False)
    logger.info("Feature experiments:\n%s", summary.to_string(index=False))

    predictions = load_untuned_predictions()
    recall = find_spot_recall(predictions, find_spot_status(predictions, train))
    recall.to_csv(FIND_SPOT_PATH, index=False)
    logger.info("Find spots:\n%s", recall.to_string(index=False))


if __name__ == "__main__":
    main()
