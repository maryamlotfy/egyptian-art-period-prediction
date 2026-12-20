"""Tests for inspect_tree.py (top levels of a fitted decision tree)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import inspect_tree
from inspect_tree import (binary_columns, fit_fold_tree, node_x, plot_top_levels,
                          short_feature_names, top_nodes_table)

FEATURE_NAMES = ["A: flint", "C: size"]
IS_BINARY = np.array([True, False])


@pytest.fixture
def toy_tree() -> DecisionTreeClassifier:
    """flint = 1 -> Prehistoric; otherwise size <= 5 -> Late, size > 5 -> New.

    Three pure groups of 4 records, so the tree is: a flint question at the
    root, a pure leaf on the right, and a size question on the left.
    """
    X = np.array([[1, 3], [1, 7], [1, 2], [1, 9],
                  [0, 1], [0, 2], [0, 3], [0, 4],
                  [0, 8], [0, 9], [0, 10], [0, 11]], dtype=float)
    y = ["Prehistoric"] * 4 + ["Late"] * 4 + ["New"] * 4
    return DecisionTreeClassifier(random_state=0).fit(X, y)


def test_top_nodes_table_describes_every_node(toy_tree):
    nodes = top_nodes_table(toy_tree, FEATURE_NAMES, IS_BINARY).set_index("path")

    assert list(nodes.index) == ["root", "L", "LL", "LR", "R"]
    assert nodes.loc["root", "question"] == "A: flint?"
    assert nodes.loc["root", "n_records"] == 12
    assert nodes.loc["root", "top_share"] == pytest.approx(0.333, abs=1e-3)
    assert nodes.loc["L", "question"] == "C: size <= 6"  # midway between 4 and 8
    assert not nodes.loc["L", "is_binary_question"]
    assert nodes.loc["R", "top_class"] == "Prehistoric"
    assert nodes.loc["R", "top_share"] == 1.0
    assert nodes.loc["LL", "top_class"] == "Late"
    assert nodes.loc["LR", "top_class"] == "New"


def test_leaves_have_no_question(toy_tree):
    nodes = top_nodes_table(toy_tree, FEATURE_NAMES, IS_BINARY).set_index("path")

    assert set(nodes.index[nodes["is_leaf"]]) == {"LL", "LR", "R"}
    assert nodes.loc[nodes["is_leaf"], "question"].isna().all()
    assert not nodes["has_more"].any()


def test_max_depth_stops_the_table_and_marks_deeper_nodes(toy_tree):
    nodes = top_nodes_table(toy_tree, FEATURE_NAMES, IS_BINARY, max_depth=1).set_index("path")

    assert list(nodes.index) == ["root", "L", "R"]
    assert nodes.loc["L", "has_more"]      # splits again below depth 1
    assert not nodes.loc["R", "has_more"]  # a real leaf


def test_node_x_places_children_under_parent():
    assert node_x("root", 2) == 0.5
    assert node_x("L", 2) == 0.25
    assert node_x("R", 2) == 0.75
    assert node_x("LR", 2) == 0.375


def test_binary_columns():
    features = np.array([[0, 1, 2.5], [1, 1, 0.0], [0, 0, 1.0]])

    assert binary_columns(features).tolist() == [True, True, False]


def test_short_feature_names_keep_group_letter_and_last_part():
    records = pd.DataFrame({"flint": [0, 1]})
    inner = ColumnTransformer([("material", "passthrough", ["flint"])])
    pipeline = Pipeline([("features", ColumnTransformer([("A_material", inner, ["flint"])])),
                         ("model", DecisionTreeClassifier())]).fit(records, ["x", "y"])

    assert short_feature_names(pipeline) == ["A: flint"]


def test_fit_fold_tree_uses_only_the_fit_part(monkeypatch):
    def small_tree():
        return Pipeline([("features", ColumnTransformer([("A_x", "passthrough", ["x"])])),
                         ("model", DecisionTreeClassifier(random_state=0))])

    monkeypatch.setattr(inspect_tree, "decision_tree", small_tree)
    train = pd.DataFrame({"x": range(6), "class_label": list("aabbcc")})
    folds = [(np.array([0, 2, 4]), np.array([1, 3, 5])),
             (np.array([1, 3, 5]), np.array([0, 2, 4]))]

    pipeline, fit_records = fit_fold_tree(train, folds, fold=2)

    assert fit_records["x"].tolist() == [1, 3, 5]
    assert pipeline.named_steps["model"].tree_.n_node_samples[0] == 3


def test_plot_top_levels_draws_one_box_per_node(toy_tree):
    nodes = top_nodes_table(toy_tree, FEATURE_NAMES, IS_BINARY)

    fig = plot_top_levels(nodes, "toy")
    boxes = [text for text in fig.axes[0].texts if text.get_bbox_patch() is not None
             and "n = " in text.get_text()]
    plt.close(fig)

    assert len(boxes) == len(nodes)
