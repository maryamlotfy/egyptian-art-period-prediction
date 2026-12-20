"""Tests for models.py (Phase 5 model factories)."""

import pytest
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_SEED

from features import (LEAKAGE_COLUMNS, MAIN_FEATURE_GROUPS, RECORD_METADATA_COLUMNS,
                      input_columns)
from sklearn.naive_bayes import BernoulliNB

from models import (DESCRIBERS, MODELS, NumericBinner, decision_tree, majority_baseline,
                    naive_bayes, tree_size)

# Columns that give the answer away: the target, the date fields it was built
# from, and the bookkeeping columns of the labelled dataset.
FORBIDDEN_COLUMNS = {"Period", "Dynasty", "Reign", "Object Date", "Object Begin Date",
                     "Object End Date", "class_label", "modeling_role", "Object ID",
                     "Object Number", *LEAKAGE_COLUMNS, *RECORD_METADATA_COLUMNS}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_model_uses_main_features_without_forbidden_columns(name):
    pipeline = MODELS[name]()
    features = pipeline.named_steps["features"]
    assert [group for group, _, _ in features.transformers] == list(MAIN_FEATURE_GROUPS)
    assert set(input_columns(features)).isdisjoint(FORBIDDEN_COLUMNS)


def test_factories_return_new_unfitted_pipelines():
    first, second = majority_baseline(), majority_baseline()
    assert first is not second
    assert not hasattr(first.named_steps["model"], "classes_")


def test_majority_baseline_model():
    model = majority_baseline().named_steps["model"]
    assert isinstance(model, DummyClassifier)
    assert model.strategy == "most_frequent"


def test_decision_tree_model():
    model = decision_tree().named_steps["model"]
    assert isinstance(model, DecisionTreeClassifier)
    assert model.class_weight == "balanced"
    assert model.random_state == RANDOM_SEED
    assert model.max_depth is None  # untuned: tuning happens in Phase 6


def test_describers_belong_to_registered_models():
    assert set(DESCRIBERS) <= set(MODELS)


def test_tree_size_of_fitted_tree():
    x = pd.DataFrame({"a": [0, 0, 1, 1]})
    fitted = Pipeline([("model", DecisionTreeClassifier(random_state=0))]).fit(
        x, np.array(["MK", "MK", "NK", "NK"]))
    assert tree_size(fitted) == {"tree_depth": 1, "tree_leaves": 2}


# --- Naive Bayes (Task 5.3) ---


def test_numeric_binner_keeps_binary_and_bins_numeric_from_fit_data():
    fit_x = np.array([[0, 1.0], [1, 2.0], [0, 4.0], [1, 8.0]])
    binner = NumericBinner(n_bins=2).fit(fit_x)
    assert binner.binary_columns_.tolist() == [0]
    assert binner.numeric_columns_.tolist() == [1]
    # Edges come from the fit data (median 3): 100 falls in the last bin.
    out = binner.transform(np.array([[1, 0.5], [0, 100.0]]))
    assert out.tolist() == [[1, 1, 0], [0, 0, 1]]
    assert binner.n_bin_columns_ == 2


def test_numeric_binner_without_numeric_columns():
    x = np.array([[0, 1], [1, 0]])
    binner = NumericBinner().fit(x)
    assert binner.discretizer_ is None
    assert binner.transform(x).tolist() == [[0, 1], [1, 0]]


def test_numeric_binner_merges_tied_bins_silently():
    import warnings
    x = np.array([[1.0], [1.0], [1.0], [1.0], [2.0], [7.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        binner = NumericBinner(n_bins=5).fit(x)
    assert binner.n_bin_columns_ < 5


def test_naive_bayes_model():
    pipeline = naive_bayes()
    assert list(pipeline.named_steps) == ["features", "bin_numeric", "model"]
    model = pipeline.named_steps["model"]
    assert isinstance(model, BernoulliNB)
    assert model.fit_prior is False and model.alpha == 1.0


def test_naive_bayes_uses_uniform_priors():
    x = pd.DataFrame({"a": [1, 1, 1, 1, 0]})
    y = np.array(["NK", "NK", "NK", "NK", "MK"])
    fitted = Pipeline([("bin_numeric", NumericBinner()),
                       ("model", BernoulliNB(fit_prior=False))]).fit(x, y)
    assert np.exp(fitted.named_steps["model"].class_log_prior_).tolist() == [0.5, 0.5]


# --- Task 5.4: K-nearest neighbors -------------------------------------------

from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402

from models import KNN_NEIGHBORS, BalancedVoteKNN, knn, knn_balanced  # noqa: E402


@pytest.mark.parametrize("factory", [knn, knn_balanced])
def test_knn_pipelines_scale_with_min_max_before_the_model(factory):
    steps = [name for name, _ in factory().steps]
    assert steps == ["features", "scale", "model"]
    assert isinstance(factory().named_steps["scale"], MinMaxScaler)


def test_knn_model_settings():
    model = knn().named_steps["model"]
    assert isinstance(model, KNeighborsClassifier)
    assert model.n_neighbors == KNN_NEIGHBORS == 15  # fixed; tuned in Phase 6
    assert model.weights == "uniform"
    assert model.metric == "minkowski" and model.p == 2  # Euclidean


def test_knn_balanced_model_settings():
    model = knn_balanced().named_steps["model"]
    assert isinstance(model, BalancedVoteKNN)
    assert model.n_neighbors == KNN_NEIGHBORS


def test_min_max_scaler_keeps_binary_features_binary():
    x = np.array([[0, 1, 1881], [1, 0, 2025], [0, 0, 1953]], dtype=float)
    scaled = MinMaxScaler().fit_transform(x)
    np.testing.assert_array_equal(scaled[:, :2], x[:, :2])
    np.testing.assert_allclose(scaled[:, 2], [0.0, 1.0, 0.5])


def _imbalanced_toy():
    """9 'big' records at 0 and 1 'rare' record at 1; a query at 0.9."""
    x = np.array([[0.0]] * 9 + [[1.0]])
    y = np.array(["big"] * 9 + ["rare"])
    return x, y


def test_balanced_vote_divides_votes_by_class_share():
    x, y = _imbalanced_toy()
    model = BalancedVoteKNN(n_neighbors=5).fit(x, y)
    np.testing.assert_allclose(model.class_shares_, [0.9, 0.1])
    # Neighbours of 0.9: the rare record and 4 big ones -> shares 0.8 / 0.2.
    # Re-weighted: 0.8 / 0.9 = 0.89 against 0.2 / 0.1 = 2.0 -> rare wins.
    assert model.predict([[0.9]])[0] == "rare"
    proba = model.predict_proba([[0.9]])[0]
    np.testing.assert_allclose(proba, np.array([0.8 / 0.9, 2.0]) / (0.8 / 0.9 + 2.0))
    # The plain vote of the same neighbours picks the majority class.
    plain = KNeighborsClassifier(n_neighbors=5).fit(x, y)
    assert plain.predict([[0.9]])[0] == "big"


def test_balanced_vote_equals_plain_vote_for_balanced_classes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3))
    y = np.repeat(["a", "b"], 20)
    query = rng.normal(size=(15, 3))
    balanced = BalancedVoteKNN(n_neighbors=5).fit(x, y).predict(query)
    plain = KNeighborsClassifier(n_neighbors=5).fit(x, y).predict(query)
    np.testing.assert_array_equal(balanced, plain)


def test_balanced_vote_is_unfitted_until_fit():
    model = BalancedVoteKNN()
    assert not hasattr(model, "classes_")
    assert model.get_params() == {"n_neighbors": KNN_NEIGHBORS}


# --- Task 5.5: linear SVM -----------------------------------------------------

from sklearn.svm import LinearSVC  # noqa: E402

from models import linear_svm, svm_iterations  # noqa: E402


def test_linear_svm_pipeline_and_settings():
    pipeline = linear_svm()
    assert [name for name, _ in pipeline.steps] == ["features", "scale", "model"]
    assert isinstance(pipeline.named_steps["scale"], MinMaxScaler)
    model = pipeline.named_steps["model"]
    assert isinstance(model, LinearSVC)
    assert model.C == 1.0  # fixed; tuned in Phase 6
    assert model.class_weight == "balanced"
    assert model.dual is False
    assert model.random_state == RANDOM_SEED


def test_svm_iterations_of_fitted_pipeline():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 2))
    y = np.repeat(["a", "b", "c"], 20)
    x[y == "b"] += 3
    x[y == "c"] -= 3
    fitted = Pipeline([("model", LinearSVC(dual=False, max_iter=500))]).fit(x, y)
    details = svm_iterations(fitted)
    assert details["svm_max_iter"] == 500
    assert 1 <= details["svm_iterations"] <= 500


# --- Task 5.6: RBF SVM and model selection -----------------------------------

from sklearn.svm import SVC  # noqa: E402

from models import parse_args, rbf_svm, selected_models, support_vector_count  # noqa: E402


def test_rbf_svm_pipeline_and_settings():
    pipeline = rbf_svm()
    assert [name for name, _ in pipeline.steps] == ["features", "scale", "model"]
    assert isinstance(pipeline.named_steps["scale"], MinMaxScaler)
    model = pipeline.named_steps["model"]
    assert isinstance(model, SVC)
    assert model.kernel == "rbf"
    assert model.C == 1.0 and model.gamma == "scale"  # fixed; tuned in Phase 6
    assert model.class_weight == "balanced"
    assert model.random_state == RANDOM_SEED


def test_support_vector_count_of_fitted_pipeline():
    x = np.array([[0.0], [0.1], [0.9], [1.0]])
    y = np.array(["a", "a", "b", "b"])
    fitted = Pipeline([("model", SVC(kernel="rbf"))]).fit(x, y)
    count = support_vector_count(fitted)["n_support_vectors"]
    assert 2 <= count <= 4


def test_selected_models_keeps_registry_order_and_defaults_to_all():
    assert list(selected_models()) == list(MODELS)
    assert list(selected_models([])) == list(MODELS)
    assert list(selected_models(["rbf_svm", "knn"])) == ["knn", "rbf_svm"]


def test_selected_models_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown models"):
        selected_models(["random_forrest"])


def test_parse_args():
    assert parse_args([]).models is None
    assert parse_args(["--models", "knn", "rbf_svm"]).models == ["knn", "rbf_svm"]


# --- Task 5.7: random forest ---------------------------------------------

from sklearn.ensemble import RandomForestClassifier  # noqa: E402

from models import RF_TREES, forest_size, random_forest  # noqa: E402


def test_random_forest_pipeline_has_no_scaler():
    pipeline = random_forest()
    assert [name for name, _ in pipeline.steps] == ["features", "model"]


def test_random_forest_settings():
    model = random_forest().named_steps["model"]
    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == RF_TREES == 500
    assert model.class_weight == "balanced"
    assert model.max_features == "sqrt"  # default; tuned in Phase 6
    assert model.max_depth is None and model.min_samples_leaf == 1
    assert model.oob_score is False  # bootstrap ignores lots, see docstring
    assert model.n_jobs == -1
    assert model.random_state == RANDOM_SEED


def test_forest_size_of_fitted_pipeline():
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array(["a", "a", "b", "b"])
    forest = RandomForestClassifier(n_estimators=3, bootstrap=False, random_state=0)
    fitted = Pipeline([("model", forest)]).fit(x, y)
    # Without bootstrap every tree sees all 4 records: one split, two leaves.
    assert forest_size(fitted) == {"forest_mean_depth": 1.0, "forest_mean_leaves": 2.0}


def test_random_forest_is_registered_last_with_describer():
    assert "random_forest" in MODELS
    assert DESCRIBERS["random_forest"] is forest_size


# --- Task 5.8: neural network --------------------------------------------

from sklearn.neural_network import MLPClassifier  # noqa: E402

from models import (MLP_HIDDEN_LAYERS, MLP_MAX_EPOCHS, BalancedMLPClassifier,  # noqa: E402
                    mlp_training, neural_network)


def test_neural_network_pipeline_and_settings():
    pipeline = neural_network()
    assert [name for name, _ in pipeline.steps] == ["features", "scale", "model"]
    assert isinstance(pipeline.named_steps["scale"], MinMaxScaler)
    model = pipeline.named_steps["model"]
    assert isinstance(model, BalancedMLPClassifier) and isinstance(model, MLPClassifier)
    assert model.hidden_layer_sizes == MLP_HIDDEN_LAYERS == (100,)
    assert model.max_iter == MLP_MAX_EPOCHS == 200
    assert model.activation == "relu" and model.solver == "adam"
    assert model.early_stopping is False  # its validation split ignores lots
    assert model.random_state == RANDOM_SEED


def test_balanced_mlp_get_params_and_clone():
    from sklearn.base import clone
    model = BalancedMLPClassifier(hidden_layer_sizes=(7,), random_state=3)
    copy = clone(model)
    assert copy.get_params()["hidden_layer_sizes"] == (7,)
    assert copy.get_params()["random_state"] == 3


def test_balanced_mlp_passes_balanced_sample_weights(monkeypatch):
    seen = {}

    def fake_fit(self, X, y, sample_weight=None):
        seen["weights"] = sample_weight
        return self

    monkeypatch.setattr(MLPClassifier, "fit", fake_fit)
    y = np.array(["big"] * 9 + ["rare"])
    BalancedMLPClassifier().fit(np.zeros((10, 1)), y)
    # 10 records / (2 classes * 9) and 10 / (2 * 1)
    np.testing.assert_allclose(seen["weights"], [10 / 18] * 9 + [5.0])


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")  # toy data
def test_balanced_mlp_predicts_rare_class_more_often_than_plain_mlp():
    rng = np.random.default_rng(0)
    big = rng.normal(0.0, 1.0, size=(190, 2))
    rare = rng.normal(1.0, 1.0, size=(10, 2))  # overlaps the big class
    x = np.vstack([big, rare])
    y = np.array(["big"] * 190 + ["rare"] * 10)
    settings = {"hidden_layer_sizes": (8,), "max_iter": 500, "random_state": 0}
    plain = MLPClassifier(**settings).fit(x, y)
    balanced = BalancedMLPClassifier(**settings).fit(x, y)
    assert (balanced.predict(x) == "rare").sum() > (plain.predict(x) == "rare").sum()


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")  # toy data
def test_mlp_training_of_fitted_pipeline():
    x = np.array([[0.0], [0.1], [0.9], [1.0]])
    y = np.array(["a", "a", "b", "b"])
    fitted = Pipeline([("model", BalancedMLPClassifier(hidden_layer_sizes=(4,), max_iter=50,
                                                       random_state=0))]).fit(x, y)
    facts = mlp_training(fitted)
    assert 1 <= facts["mlp_epochs"] <= 50 and facts["mlp_max_epochs"] == 50
    assert facts["mlp_final_loss"] > 0


def test_neural_network_is_registered_last_with_describer():
    assert list(MODELS)[-1] == "neural_network"
    assert DESCRIBERS["neural_network"] is mlp_training
