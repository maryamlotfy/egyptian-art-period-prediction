"""Phase 5: the classification models, each as an unfitted Pipeline factory.

Every factory returns a new ``Pipeline`` whose first step is the Task 4.9
main feature transformer (groups A-G) and whose last step is the model, so
the whole chain is fitted inside each training fold by
:func:`evaluation.evaluate_model`. Models are added to :data:`MODELS` one
task at a time (Task 5.1: majority-class baseline; 5.2: decision tree;
5.3: Naive Bayes; 5.4: K-nearest neighbors, plain and balanced vote;
5.5: linear SVM; 5.6: RBF SVM; 5.7: random forest; 5.8: neural network).

Run from the project root (after run_03_clean.py):
    .venv/bin/python run_05_models.py              # every model
    .venv/bin/python models.py --models rbf_svm    # only the named models
"""

import argparse
import logging
import warnings
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from config import RANDOM_SEED
from evaluation import (Describer, evaluate_model, grouped_folds, load_training_records,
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


def decision_tree() -> Pipeline:
    """Task 5.2: an untuned decision tree with balanced class weights.

    scikit-learn defaults (Gini impurity, no depth limit, leaves of one
    record allowed): the tree grows until its leaves are pure, so it is
    expected to overfit. Depth and leaf size are tuned only in Phase 6
    (nested grouped CV). ``class_weight="balanced"`` weights each class by
    n_records / (n_classes * n_records_of_class) of the fold's training
    part, so rare periods count as much as New Kingdom in total. No scaling:
    a tree's splits do not depend on the scale of a feature.
    """
    return Pipeline([
        ("features", main_feature_transformer()),
        ("model", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_SEED)),
    ])


def tree_size(pipeline: Pipeline) -> dict[str, float]:
    """Depth and number of leaves of a fitted pipeline's tree."""
    tree = pipeline.named_steps["model"]
    return {"tree_depth": int(tree.get_depth()), "tree_leaves": int(tree.get_n_leaves())}


# Number of quantile bins for each numeric feature before Bernoulli Naive
# Bayes (Task 5.3): quintiles as a starting value, tuned in Phase 6.
NB_NUMERIC_BINS: int = 5


class NumericBinner(BaseEstimator, TransformerMixin):
    """Turn the numeric (non-0/1) columns of a feature matrix into 0/1 bin columns.

    During ``fit`` it finds the columns whose values are not all 0 or 1 (in
    the main features: ``n_materials``, ``log10_dim_max_cm``,
    ``AccessionYear``, ``dim_n_measurements``) and learns quantile bin edges
    for them from the fit data only. ``transform`` returns the 0/1 columns
    unchanged, followed by one 0/1 column per bin of each numeric column.
    Values outside the fitted range fall into the first or last bin.

    Columns with many tied values get fewer bins than ``n_bins``: e.g. most
    records have exactly one material, so several quantile edges coincide
    and scikit-learn merges those bins (its warning about this is
    suppressed; the real number of bins is in ``n_bin_columns_``).

    Example: a column of sizes [1, 2, 4, 8, 16] with ``n_bins=5`` becomes
    five 0/1 columns, one per size range.
    """

    def __init__(self, n_bins: int = NB_NUMERIC_BINS):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        is_binary = np.isin(X, (0.0, 1.0)).all(axis=0)
        self.binary_columns_ = np.flatnonzero(is_binary)
        self.numeric_columns_ = np.flatnonzero(~is_binary)
        self.discretizer_ = None
        self.n_bin_columns_ = 0
        if len(self.numeric_columns_):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Bins whose width are too small")
                self.discretizer_ = KBinsDiscretizer(
                    n_bins=self.n_bins, encode="onehot-dense", strategy="quantile",
                    random_state=RANDOM_SEED).fit(X[:, self.numeric_columns_])
            self.n_bin_columns_ = int(self.discretizer_.n_bins_.sum())
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        parts = [X[:, self.binary_columns_]]
        if self.discretizer_ is not None:
            parts.append(self.discretizer_.transform(X[:, self.numeric_columns_]))
        return np.hstack(parts)


def naive_bayes() -> Pipeline:
    """Task 5.3: Bernoulli Naive Bayes with uniform class priors.

    ``BernoulliNB`` models each feature as present/absent, which fits the
    710 or so 0/1 features; the few numeric features are first turned into
    quantile-bin 0/1 columns by :class:`NumericBinner` (fitted inside the
    fold). Naive Bayes has no ``class_weight``; ``fit_prior=False`` gives
    every class the same prior probability (1/11) instead of its share of
    the training part, which plays the same role. ``alpha=1.0`` (Laplace
    smoothing, the default) is tuned in Phase 6.
    """
    return Pipeline([
        ("features", main_feature_transformer()),
        ("bin_numeric", NumericBinner()),
        ("model", BernoulliNB(alpha=1.0, fit_prior=False)),
    ])


def binned_size(pipeline: Pipeline) -> dict[str, float]:
    """Number of numeric columns binned and of bin columns they became."""
    binner = pipeline.named_steps["bin_numeric"]
    return {"n_numeric_binned": len(binner.numeric_columns_),
            "n_bin_columns": binner.n_bin_columns_}


# Number of neighbours for KNN (Task 5.4): a fixed starting value, tuned in
# Phase 6. Larger than scikit-learn's default of 5 because the fit part has
# many identical feature rows (fold 1: 13,011 distinct rows of 18,306), so
# 5 neighbours often all come from one set of copies; much smaller than the
# rarest class (Prehistoric, 114 fit records in fold 1).
KNN_NEIGHBORS: int = 15


def knn_classifier(n_neighbors: int = KNN_NEIGHBORS) -> KNeighborsClassifier:
    """The KNN settings shared by both KNN models of Task 5.4.

    Euclidean distance (scikit-learn's default ``minkowski`` with ``p=2``):
    on min-max-scaled 0/1 features its square is the number of features in
    which two records differ, plus the squared differences of the 4 numeric
    features. ``weights="uniform"``: every neighbour has one vote, so a set
    of identical copies (distance 0) does not decide alone.
    ``algorithm="brute"`` compares with every fit record directly, which
    is fast here (about 0.3 s for a test part) and avoids tree indexes that
    do not help with about 700 dimensions.
    """
    return KNeighborsClassifier(n_neighbors=n_neighbors, weights="uniform",
                                algorithm="brute", n_jobs=-1)


class BalancedVoteKNN(ClassifierMixin, BaseEstimator):
    """KNN whose neighbour votes are divided by each class's share of the fit data.

    KNN has no ``class_weight``. This classifier plays that role: a fitted
    :class:`~sklearn.neighbors.KNeighborsClassifier` gives the share of the
    k neighbours in each class, each share is divided by the class's share
    of the fit records, and the class with the largest result is predicted.
    It is the vote counterpart of ``fit_prior=False`` in Naive Bayes.

    Example (k = 15): 14 New Kingdom neighbours and 1 Prehistoric
    neighbour, with class shares 0.52 and 0.006, give scores of about
    (14/15) / 0.52 = 1.8 and (1/15) / 0.006 = 10.7, so Prehistoric is
    predicted. A single neighbour of a rare class can therefore win; that
    is the price of the correction and is reported with the results.

    Ties are broken in favour of the class that comes first in
    ``classes_`` (alphabetical order), as in scikit-learn's own KNN.
    """

    def __init__(self, n_neighbors: int = KNN_NEIGHBORS):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.knn_ = knn_classifier(self.n_neighbors).fit(X, y)
        self.classes_ = self.knn_.classes_
        counts = pd.Series(np.asarray(y)).value_counts().reindex(self.classes_)
        self.class_shares_ = (counts / counts.sum()).to_numpy(dtype=float)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Re-weighted neighbour shares, normalised to sum to 1 per record."""
        scores = self.knn_.predict_proba(X) / self.class_shares_
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def knn() -> Pipeline:
    """Task 5.4: plain KNN (k = 15, majority vote of the neighbours).

    ``MinMaxScaler`` (fitted on the fold's training part) maps every
    feature to [0, 1]: the 0/1 features stay 0/1 and the 4 numeric
    features (e.g. ``AccessionYear``, 1881-2025) can no longer dominate the
    distance. ``StandardScaler`` was rejected: it would turn the 1 of a
    rare 0/1 feature into a very large value (135 for a feature present in
    one fit record of fold 1), so that feature alone would decide the
    distance. No class-imbalance correction: see :func:`knn_balanced`.
    """
    return Pipeline([
        ("features", main_feature_transformer()),
        ("scale", MinMaxScaler()),
        ("model", knn_classifier()),
    ])


def knn_balanced() -> Pipeline:
    """Task 5.4: the same KNN with class-balanced votes (:class:`BalancedVoteKNN`)."""
    return Pipeline([
        ("features", main_feature_transformer()),
        ("scale", MinMaxScaler()),
        ("model", BalancedVoteKNN()),
    ])


def linear_svm() -> Pipeline:
    """Task 5.5: linear SVM (one-vs-rest) with balanced class weights.

    ``LinearSVC`` learns one weight per feature for each of the 11 periods
    ("this period against the rest") and predicts the period with the
    highest score ``w . x + b``. Settings: ``C=1.0`` (default; tuned in
    Phase 6), L2 penalty, squared hinge loss, ``class_weight="balanced"``
    (as for the tree), ``dual=False`` (the primal problem, suited to more
    records than features: about 18,000 against about 700).

    ``MinMaxScaler`` as for KNN: the 0/1 features stay 0/1, so a weight is
    the effect of a feature being present. On fold 1 this converged in
    133 iterations (0.4 s); with ``StandardScaler`` liblinear had not
    converged after 1,000 iterations (168 s).
    """
    return Pipeline([
        ("features", main_feature_transformer()),
        ("scale", MinMaxScaler()),
        ("model", LinearSVC(C=1.0, class_weight="balanced", dual=False,
                            random_state=RANDOM_SEED)),
    ])


def svm_iterations(pipeline: Pipeline) -> dict[str, float]:
    """Iterations liblinear needed (largest over the 11 one-vs-rest problems).

    Equal to ``max_iter`` (1,000) means the solver stopped before it
    converged.
    """
    model = pipeline.named_steps["model"]
    return {"svm_iterations": int(np.max(model.n_iter_)),
            "svm_max_iter": int(model.max_iter)}


# Kernel cache of the RBF SVM in MB (scikit-learn's default is 200): a larger
# cache only makes fitting faster; it does not change the result.
SVM_CACHE_MB: int = 1000


def rbf_svm() -> Pipeline:
    """Task 5.6: SVM with an RBF (Gaussian) kernel and balanced class weights.

    The kernel ``exp(-gamma * distance**2)`` measures how similar two
    records are (1 = identical, near 0 = far apart), so the model can learn
    combinations of features that a linear SVM cannot. ``SVC`` trains one
    model per pair of periods (one-vs-one: 55 models for 11 periods).
    Settings: ``C=1.0`` and ``gamma="scale"`` (defaults; both tuned together
    in Phase 6), ``class_weight="balanced"``. On fold 1, ``gamma="scale"``
    is 1 / (n_features * variance) = 0.078; at the median squared distance
    between two random records (22.0) the kernel is 0.179, so it is
    neither almost 0 nor almost 1 for typical pairs.

    ``MinMaxScaler`` as for KNN and the linear SVM: the kernel depends on
    distances, so all features must be on the same scale. Exact ``SVC``
    (not an approximation): about 63 s per fold on fold 1, fit plus both
    predictions.
    """
    return Pipeline([
        ("features", main_feature_transformer()),
        ("scale", MinMaxScaler()),
        ("model", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                      cache_size=SVM_CACHE_MB, random_state=RANDOM_SEED)),
    ])


def support_vector_count(pipeline: Pipeline) -> dict[str, float]:
    """Number of training records the fitted RBF SVM keeps as support vectors."""
    return {"n_support_vectors": int(pipeline.named_steps["model"].n_support_.sum())}


# Number of trees in the random forest (Task 5.7). More trees do not add
# overfitting; they only lower the variance of the averaged vote until it
# levels off. 500 trees fit in about 1 s on fold 1; whether fewer would do
# is checked in Phase 6.
RF_TREES: int = 500


def random_forest() -> Pipeline:
    """Task 5.7: an untuned random forest with balanced class weights.

    ``RF_TREES`` full-depth decision trees. Each tree learns from a bootstrap
    sample of the fold's training part (records drawn with replacement) and
    each split chooses among a random subset of sqrt(n_features) features
    (26 of 714 on fold 1). The forest predicts the period with the highest
    mean probability over the trees. Averaging trees that make different
    mistakes lowers the variance of one overfitted tree (Task 5.2).

    Settings: scikit-learn defaults (Gini, no depth limit, leaves of one
    record, ``max_features="sqrt"``; tuned in Phase 6),
    ``class_weight="balanced"`` as for the other models, all CPU cores. No
    scaling: tree splits do not depend on the scale of a feature. The
    out-of-bag score is not used: the bootstrap draws records, not lots, so
    an out-of-bag record usually has lot-mates inside the sample and the
    score would be optimistic.
    """
    return Pipeline([
        ("features", main_feature_transformer()),
        ("model", RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced",
                                         n_jobs=-1, random_state=RANDOM_SEED)),
    ])


def forest_size(pipeline: Pipeline) -> dict[str, float]:
    """Mean depth and mean number of leaves of the fitted forest's trees."""
    trees = pipeline.named_steps["model"].estimators_
    return {"forest_mean_depth": round(float(np.mean([t.get_depth() for t in trees])), 1),
            "forest_mean_leaves": round(float(np.mean([t.get_n_leaves() for t in trees])), 1)}


# Neural network (Task 5.8): one hidden layer of 100 ReLU neurons and at most
# 200 epochs, scikit-learn's defaults. On fold 1 training stops by itself
# after 178 epochs (8.4 s). Size, depth and regularization are tuned in Phase 6.
MLP_HIDDEN_LAYERS: tuple[int, ...] = (100,)
MLP_MAX_EPOCHS: int = 200


class BalancedMLPClassifier(MLPClassifier):
    """``MLPClassifier`` that weights each training record by its class.

    ``MLPClassifier`` has no ``class_weight`` setting, but its ``fit``
    accepts ``sample_weight``, and the evaluation harness calls
    ``pipeline.fit(X, y)`` without weights. This subclass computes the
    balanced weights n_records / (n_classes * n_records_of_class) from the
    ``y`` it is fitted on (the fold's training part), the same weights as
    ``class_weight="balanced"`` in the other models (fold 1: 0.176 for
    New Kingdom, 14.6 for Prehistoric). All settings are those of
    ``MLPClassifier``.
    """

    def fit(self, X, y):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def neural_network() -> Pipeline:
    """Task 5.8: an untuned one-hidden-layer neural network with balanced weights.

    714 inputs (fold 1) -> 100 ReLU neurons -> 11 softmax outputs, trained
    with Adam (learning rate 0.001, mini-batches of 200 records) to minimize
    the weighted cross-entropy loss, with a small L2 penalty
    (``alpha=0.0001``). Training stops when the loss improves by less than
    0.0001 for 10 epochs in a row, or after ``MLP_MAX_EPOCHS`` epochs.
    ``early_stopping`` is not used: its validation set is a random sample
    of records, not of lots, so lot-mates of the validation records would
    be in the training data.

    ``MinMaxScaler`` as for KNN and the SVMs: gradient-based training
    needs features on the same scale (``AccessionYear`` is about 1900,
    most features are 0/1).
    """
    return Pipeline([
        ("features", main_feature_transformer()),
        ("scale", MinMaxScaler()),
        ("model", BalancedMLPClassifier(hidden_layer_sizes=MLP_HIDDEN_LAYERS,
                                        max_iter=MLP_MAX_EPOCHS, random_state=RANDOM_SEED)),
    ])


def mlp_training(pipeline: Pipeline) -> dict[str, float]:
    """Number of training epochs and final training loss of the fitted network."""
    model = pipeline.named_steps["model"]
    return {"mlp_epochs": int(model.n_iter_), "mlp_max_epochs": int(model.max_iter),
            "mlp_final_loss": round(float(model.loss_), 4)}


# Model name -> factory. The name is used in every output file name.
MODELS: dict[str, Callable[[], Pipeline]] = {
    "majority_baseline": majority_baseline,
    "decision_tree": decision_tree,
    "naive_bayes": naive_bayes,
    "knn": knn,
    "knn_balanced": knn_balanced,
    "linear_svm": linear_svm,
    "rbf_svm": rbf_svm,
    "random_forest": random_forest,
    "neural_network": neural_network,
}

# Model name -> function that describes the fitted pipeline of each fold.
DESCRIBERS: dict[str, Describer] = {
    "decision_tree": tree_size,
    "naive_bayes": binned_size,
    "linear_svm": svm_iterations,
    "rbf_svm": support_vector_count,
    "random_forest": forest_size,
    "neural_network": mlp_training,
}


def selected_models(names: Sequence[str] | None = None) -> dict[str, Callable[[], Pipeline]]:
    """The factories of the named models, in :data:`MODELS` order; all if ``names`` is empty.

    Raises:
        ValueError: If a name is not a key of :data:`MODELS`.
    """
    if not names:
        return dict(MODELS)
    unknown = sorted(set(names) - set(MODELS))
    if unknown:
        raise ValueError(f"Unknown models: {unknown}; choose from {list(MODELS)}")
    return {name: factory for name, factory in MODELS.items() if name in names}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line options: ``--models NAME [NAME ...]`` (default: every model)."""
    parser = argparse.ArgumentParser(description="Evaluate Phase 5 models on the grouped folds.")
    parser.add_argument("--models", nargs="+", metavar="NAME",
                        help=f"models to evaluate (default: all of {list(MODELS)})")
    return parser.parse_args(argv)


def main(model_names: Sequence[str] | None = None) -> None:
    """Evaluate the selected models (default: all of :data:`MODELS`) and save the results.

    Rows of models that are not run stay unchanged in ``fold_scores.csv``
    (see :func:`evaluation.save_fold_scores`).
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    models = selected_models(model_names)
    train = load_training_records()
    folds = grouped_folds(train)
    logger.info("Training records: %d in %d folds; models: %s", len(train), len(folds),
                ", ".join(models))

    results = []
    for name, make_pipeline in models.items():
        result = evaluate_model(name, make_pipeline, train, folds, DESCRIBERS.get(name))
        save_result(result)
        results.append(result)
    summary = save_fold_scores(results)
    logger.info("Model summary (mean and std over folds):\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main(parse_args().models)
