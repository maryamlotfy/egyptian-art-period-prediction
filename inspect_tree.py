"""Phase 5, Task 5.2 support: look inside one fitted decision tree.

The Task 5.2 tree has 64-75 levels and about 2,400-2,900 leaves per fold,
far too many to draw. This module refits the tree of one fold (the same
``models.decision_tree`` pipeline on the same fold's training part as in
``run_05_models.py``) and describes only its top levels:

* ``outputs/models/decision_tree_fold1_top_nodes.csv``: one row per node
  down to :data:`TOP_DEPTH` (its question, records and dominant period).
* ``outputs/figures/decision_tree_fold1_top.png``: the same nodes drawn as
  a tree.

Run from the project root (after run_03_clean.py):
    .venv/bin/python run_05_models.py
"""

import logging

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from config import OUTPUT_DIR  # noqa: E402
from evaluation import (MODELS_DIR, TARGET_COLUMN, grouped_folds,  # noqa: E402
                        load_training_records)
from models import decision_tree  # noqa: E402

FOLD = 1  # one fold is enough as an example; folds are numbered from 1 as in fold_scores.csv
TOP_DEPTH = 3  # root = depth 0; 3 levels below it = at most 15 nodes, still readable
NODES_PATH = MODELS_DIR / f"decision_tree_fold{FOLD}_top_nodes.csv"
FIGURE_PATH = OUTPUT_DIR / "figures" / f"decision_tree_fold{FOLD}_top.png"

# Same colours as the other project figures (plot_class_distribution.py).
NODE_COLOR = "#257de0"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
EDGE_COLOR = "#999999"

logger = logging.getLogger(__name__)


def fit_fold_tree(train: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]],
                  fold: int = FOLD) -> tuple[Pipeline, pd.DataFrame]:
    """Fit the Task 5.2 decision-tree pipeline on one fold's training part.

    Args:
        train: Training records (from :func:`evaluation.load_training_records`).
        folds: ``(fit_index, test_index)`` pairs from :func:`evaluation.grouped_folds`.
        fold: Fold number, counted from 1 as in ``fold_scores.csv``.

    Returns:
        The fitted pipeline and the records it was fitted on (the test part
        of the fold is never seen).
    """
    fit_index, _ = folds[fold - 1]
    fit_records = train.iloc[fit_index]
    pipeline = decision_tree().fit(fit_records, fit_records[TARGET_COLUMN])
    return pipeline, fit_records


def short_feature_names(pipeline: Pipeline) -> list[str]:
    """Readable feature names: group letter plus the last part of the name.

    scikit-learn names a feature after every transformer it went through,
    e.g. ``A_material__material__primary_material_flint``. This keeps the
    group letter and the last part: ``A: primary_material_flint``.
    """
    names = pipeline.named_steps["features"].get_feature_names_out()
    return [f"{name[0]}: {name.rsplit('__', 1)[-1]}" for name in names]


def binary_columns(features: np.ndarray) -> np.ndarray:
    """Boolean mask of the columns whose values are all 0 or 1."""
    return np.isin(np.asarray(features, dtype=float), (0.0, 1.0)).all(axis=0)


def top_nodes_table(tree: DecisionTreeClassifier, feature_names: list[str],
                    is_binary: np.ndarray, max_depth: int = TOP_DEPTH) -> pd.DataFrame:
    """One row per node of a fitted tree, from the root down to ``max_depth``.

    A node sends a record left when ``feature <= threshold``. For a 0/1
    feature the threshold is 0.5, so left means "no" (0) and right "yes" (1).

    Columns:
        path: ``root``, then one letter per step (``L`` left, ``R`` right).
        depth, n_records (records reaching the node, not weighted),
        feature, threshold, question (empty for a leaf),
        top_class and top_share: the period with the largest **weighted**
        share at the node (the tree uses balanced class weights) and that share,
        is_leaf: True if the tree really ends here, has_more: True if the
        node splits further below ``max_depth``.
    """
    nodes = tree.tree_
    rows = []

    def visit(node: int, depth: int, path: str) -> None:
        is_leaf = nodes.children_left[node] == -1
        weights = nodes.value[node][0]
        top = int(np.argmax(weights))
        feature = threshold = question = None
        if not is_leaf:
            feature = feature_names[nodes.feature[node]]
            threshold = float(nodes.threshold[node])
            question = (f"{feature}?" if is_binary[nodes.feature[node]]
                        else f"{feature} <= {threshold:.3g}")
        rows.append({"path": path or "root", "depth": depth,
                     "n_records": int(nodes.n_node_samples[node]),
                     "feature": feature, "threshold": threshold, "question": question,
                     "is_binary_question": (not is_leaf) and bool(is_binary[nodes.feature[node]]),
                     "top_class": tree.classes_[top],
                     "top_share": round(float(weights[top] / weights.sum()), 3),
                     "is_leaf": is_leaf, "has_more": (not is_leaf) and depth == max_depth})
        if not is_leaf and depth < max_depth:
            visit(nodes.children_left[node], depth + 1, path + "L")
            visit(nodes.children_right[node], depth + 1, path + "R")

    visit(0, 0, "")
    return pd.DataFrame(rows)


def node_x(path: str, max_depth: int) -> float:
    """Horizontal position in [0, 1] of a node, from its path.

    The bottom row has 2 ** max_depth slots; a node sits above the middle of
    the slots below it. Example (max_depth 2): root 0.5, L 0.25, R 0.75.
    """
    steps = "" if path == "root" else path
    low, width = 0.0, 1.0
    for step in steps:
        width /= 2
        if step == "R":
            low += width
    return low + width / 2


def node_fill(top_share: float) -> tuple[float, float, float]:
    """Opaque box colour: :data:`NODE_COLOR` mixed with white, darker for purer nodes.

    Mixing by hand (not with transparency) keeps the edges from showing
    through the boxes.
    """
    strength = 0.08 + 0.45 * top_share
    color = np.array(matplotlib.colors.to_rgb(NODE_COLOR))
    return tuple(1 - strength * (1 - color))


def plot_top_levels(nodes: pd.DataFrame, title: str) -> plt.Figure:
    """Draw the nodes of :func:`top_nodes_table` as a tree.

    Each box shows the question, the number of records and the dominant
    period with its weighted share; the darker the box, the purer the node.
    Edges are labelled no/yes for 0/1 questions and <=/> for numeric ones.
    """
    max_depth = int(nodes["depth"].max())
    by_path = nodes.set_index("path")
    fig, ax = plt.subplots(figsize=(2.3 * 2 ** max_depth, 2.2 * (max_depth + 1)), dpi=130)
    y_of = {depth: 1 - depth / max(max_depth, 1) for depth in range(max_depth + 1)}

    for path, node in by_path.iterrows():
        x, y = node_x(path, max_depth), y_of[node["depth"]]
        if path != "root":
            parent_path = path[:-1] or "root"
            parent = by_path.loc[parent_path]
            px, py = node_x(parent_path, max_depth), y_of[parent["depth"]]
            ax.plot([px, x], [py, y], color=EDGE_COLOR, linewidth=0.9, zorder=1)
            went_left = path[-1] == "L"
            label = (("no" if went_left else "yes") if parent["is_binary_question"]
                     else ("<=" if went_left else ">"))
            ax.text((px + x) / 2, (py + y) / 2, label, fontsize=7.5, color=TEXT_SECONDARY,
                    ha="center", va="center", backgroundcolor="white", zorder=2)
        lines = [node["question"] if pd.notna(node["question"]) else "leaf",
                 f"n = {node['n_records']:,}",
                 f"{node['top_class']} {node['top_share']:.0%}"]
        if node["has_more"]:
            lines.append("(more levels below)")
        ax.text(x, y, "\n".join(lines), ha="center", va="center", fontsize=7.5,
                color=TEXT_PRIMARY, zorder=3,
                bbox={"boxstyle": "round,pad=0.45", "edgecolor": NODE_COLOR,
                      "facecolor": node_fill(node["top_share"])})

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.15, 1.12)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11, color=TEXT_PRIMARY)
    fig.text(0.01, 0.01,
             "Shares use the balanced class weights. Left branch: feature <= threshold "
             "(for 0/1 features: no). Group letters A-G as in docs/DATA_DICTIONARY.md.",
             fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def main() -> None:
    """Refit the fold's tree, then save its top-node table and figure."""
    train = load_training_records()
    pipeline, fit_records = fit_fold_tree(train, grouped_folds(train))
    tree = pipeline.named_steps["model"]
    is_binary = binary_columns(pipeline.named_steps["features"].transform(fit_records))
    nodes = top_nodes_table(tree, short_feature_names(pipeline), is_binary)

    NODES_PATH.parent.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(NODES_PATH, index=False)
    title = (f"Decision tree, fold {FOLD}: top {TOP_DEPTH} levels of {tree.get_depth()} "
             f"({tree.get_n_leaves():,} leaves, {len(fit_records):,} training records)")
    fig = plot_top_levels(nodes, title)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, facecolor="white")
    plt.close(fig)
    logger.info("Saved %s and %s", NODES_PATH.relative_to(OUTPUT_DIR.parent),
                FIGURE_PATH.relative_to(OUTPUT_DIR.parent))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
