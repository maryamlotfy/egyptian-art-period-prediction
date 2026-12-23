"""Task 6.7: the four figures that summarize Phase 6.

* ``model_comparison.png``: Macro F1 of the 8 tuned models on the three splits;
* ``feature_ablation.png``: loss of Macro F1 when a feature group is left out;
* ``final_f1_by_period.png``: F1 of the final model per period;
* ``final_confusion.png``: where the final model puts the objects of each period.

Input: the CSV files of repeat_seeds.py, feature_experiments.py and
final_model.py. Nothing is fitted.

Run from the project root:
    .venv/bin/python plot_evaluation.py
"""

import logging
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config import OUTPUT_DIR  # noqa: E402
from feature_experiments import EXPERIMENT_MODELS, FEATURE_SUMMARY_PATH  # noqa: E402
from features import MAIN_FEATURE_GROUPS  # noqa: E402
from final_model import CONFUSION_PATH, PER_CLASS_PATH  # noqa: E402
from plot_class_distribution import (BAR_COLOR, GRID_COLOR, TEXT_PRIMARY,  # noqa: E402
                                     TEXT_SECONDARY)
from repeat_seeds import SEED_SUMMARY_PATH, SEEDS  # noqa: E402

FIGURES_DIR: Path = OUTPUT_DIR / "figures"

# Reference palette, categorical slots 1-3 in their fixed order.
MODEL_COLORS: dict[str, str] = dict(zip(EXPERIMENT_MODELS, (BAR_COLOR, "#f47230", "#00b894")))
SEQUENTIAL_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
RANGE_COLOR = "#9dc8f7"

MODEL_LABELS: dict[str, str] = {
    "rbf_svm": "RBF SVM", "random_forest": "Random forest", "neural_network": "Neural network",
    "linear_svm": "Linear SVM", "naive_bayes": "Naive Bayes", "knn_balanced": "KNN, balanced",
    "knn": "KNN, plain", "decision_tree": "Decision tree"}
GROUP_LABELS: dict[str, str] = {
    "A_material": "A  Material", "B_object_type": "B  Object type", "C_size": "C  Size",
    "D_find_context": "D  Find context", "E_acquisition": "E  Acquisition",
    "F_documentation": "F  Documentation", "G_title_text": "G  Title text"}

logger = logging.getLogger(__name__)


def signed(value: float) -> str:
    """Three decimals with sign, halves rounded away from zero as in RESULTS.md."""
    return f"{value + (1e-9 if value >= 0 else -1e-9):+.3f}"


def style_axis(ax: plt.Axes, title: str, x_label: str) -> None:
    """The project's figure style: left title, light vertical grid, no frame."""
    ax.set_title(title, loc="left", fontsize=11, color=TEXT_PRIMARY, pad=12)
    ax.set_xlabel(x_label, color=TEXT_SECONDARY, fontsize=9)
    ax.xaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.5, length=0)
    ax.tick_params(axis="y", colors=TEXT_PRIMARY)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)


def finish(fig: plt.Figure, note: str) -> plt.Figure:
    """Add the source note below the plot."""
    fig.text(0.01, 0.01, note, fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def _range_and_mean(ax: plt.Axes, y: int, low: float, high: float, mean: float) -> None:
    """One row: a line from the lowest to the highest split and a dot at the mean."""
    ax.plot([low, high], [y, y], color=RANGE_COLOR, linewidth=5, solid_capstyle="round", zorder=2)
    ax.scatter([mean], [y], s=70, color=BAR_COLOR, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(high + 0.015, y, f"{mean:.2f}", va="center", fontsize=8.5, color=TEXT_PRIMARY)


def plot_model_comparison(seeds: pd.DataFrame) -> plt.Figure:
    """Mean and range over the splits of every tuned model, best at the top."""
    data = seeds[seeds["version"] == "tuned"].sort_values("macro_f1_mean", ignore_index=True)
    splits = data[[f"macro_f1_seed{seed}" for seed in SEEDS]]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    for y, row in data.iterrows():
        _range_and_mean(ax, y, splits.loc[y].min(), splits.loc[y].max(), row["macro_f1_mean"])
    ax.set_yticks(range(len(data)), data["model"].map(MODEL_LABELS))
    ax.set_xlim(0, 0.7)
    style_axis(ax, "Four models lead on every split; the tuned RBF SVM is first by a small margin",
               "Macro F1 (dot: mean of 3 splits; line: lowest to highest split)")
    return finish(fig, "Nested grouped CV, 15 test folds. Always predicting New Kingdom gives 0.06.")


def plot_ablation(summary: pd.DataFrame) -> plt.Figure:
    """Change of Macro F1 without each feature group, three models side by side."""
    table = (summary[summary["experiment"].str.startswith("without_")]
             .assign(group=lambda d: d["experiment"].str.removeprefix("without_"))
             .pivot(index="group", columns="model", values="difference")
             .loc[list(MAIN_FEATURE_GROUPS)])
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]  # largest loss on top
    fig, ax = plt.subplots(figsize=(8, 5.4), dpi=150)
    height = 0.25
    for number, model in enumerate(EXPERIMENT_MODELS):
        offsets = [y + (1 - number) * height for y in range(len(table))]
        ax.barh(offsets, table[model], height=height, color=MODEL_COLORS[model],
                edgecolor="white", linewidth=1, label=MODEL_LABELS[model])
        for y, value in zip(offsets, table[model]):
            ax.text(value + (0.0015 if value >= 0 else -0.0015), y, signed(value), va="center",
                    ha="left" if value >= 0 else "right", fontsize=7, color=TEXT_SECONDARY)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_yticks(range(len(table)), [GROUP_LABELS[group] for group in table.index])
    ax.set_xlim(table.min().min() - 0.015, table.max().max() + 0.015)
    style_axis(ax, "Without the find context every model loses most",
               "Change in Macro F1 when the group is left out")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=TEXT_PRIMARY)
    return finish(fig, "Untuned models, mean of 15 grouped test folds in 3 splits.")


def plot_f1_by_period(per_class: pd.DataFrame) -> plt.Figure:
    """F1 of the final model per period, in chronological order from the top."""
    data = per_class.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    for y, row in data.iterrows():
        _range_and_mean(ax, y, row["f1_min"], row["f1_max"], row["f1"])
    labels = [f"{row.class_label}  ({row.support:,})" for row in data.itertuples()]
    ax.set_yticks(range(len(data)), labels)
    ax.set_xlim(0, 1)
    style_axis(ax, "Final model: F1 per period",
               "F1 (dot: mean of 3 splits; line: lowest to highest split)")
    return finish(fig, "Tuned RBF SVM, out-of-fold predictions. In brackets: number of records.")


def plot_confusion(confusion: pd.DataFrame) -> plt.Figure:
    """Confusion matrix in per cent of each true period."""
    percent = confusion.div(confusion.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9.2, 7.4), dpi=150)
    ax.imshow(percent.to_numpy(), cmap=SEQUENTIAL_CMAP, vmin=0, vmax=100, aspect="auto")
    for y, row in enumerate(percent.to_numpy()):
        for x, value in enumerate(row):
            if value >= 1:
                ax.text(x, y, f"{value:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if value >= 45 else TEXT_PRIMARY)
    ax.set_xticks(range(len(percent)), percent.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(percent)), percent.index)
    ax.tick_params(colors=TEXT_PRIMARY, labelsize=8.5, length=0)
    ax.set_xlabel("Predicted period", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("Catalogued period", color=TEXT_SECONDARY, fontsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Final model: where the objects of each period go (% of the row)", loc="left",
                 fontsize=11, color=TEXT_PRIMARY, pad=12)
    return finish(fig, "Tuned RBF SVM, out-of-fold predictions of 3 splits. "
                       "Diagonal = recall. Values below 1% are left empty.")


FIGURES: dict[str, tuple[Callable[[pd.DataFrame], plt.Figure], Path, int | None]] = {
    "model_comparison": (plot_model_comparison, SEED_SUMMARY_PATH, None),
    "feature_ablation": (plot_ablation, FEATURE_SUMMARY_PATH, None),
    "final_f1_by_period": (plot_f1_by_period, PER_CLASS_PATH, None),
    "final_confusion": (plot_confusion, CONFUSION_PATH, 0),
}


def main() -> None:
    """Draw and save all four figures."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, (plot, path, index_column) in FIGURES.items():
        fig = plot(pd.read_csv(path, index_col=index_column))
        fig.savefig(FIGURES_DIR / f"{name}.png", facecolor="white")
        plt.close(fig)
        logger.info("Saved %s.png", name)


if __name__ == "__main__":
    main()
