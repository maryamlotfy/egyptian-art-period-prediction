"""Phase 8: four figures of the supporting analyses.

* ``rule_coverage.png``: records described by at least one rule, per period;
* ``missing_by_acquisition.png``: missing find region and excavation by the way
  objects were acquired;
* ``lot_agreement.png``: how alike two objects of one lot are, against chance;
* ``feature_ladder.png``: Macro F1 as feature groups are added.

Input: the CSV files in ``outputs/supporting/``. Nothing is fitted.

Run from the project root:
    .venv/bin/python plot_supporting.py
"""

import logging
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from association_rules import PERIODS_PATH  # noqa: E402
from collection_structure import AGREEMENT_PATH  # noqa: E402
from feature_ladder import LADDER_PATH  # noqa: E402
from missing_patterns import GROUPS_PATH, MIN_METHOD_RECORDS  # noqa: E402
from plot_class_distribution import BAR_COLOR, TEXT_PRIMARY  # noqa: E402
from plot_evaluation import FIGURES_DIR, RANGE_COLOR, finish, style_axis  # noqa: E402

STEP_LABELS: dict[str, str] = {
    "A-C": "Object only: material, type, size", "A-D": "+ find context",
    "A-E": "+ acquisition", "A-G": "+ documentation and title text"}

logger = logging.getLogger(__name__)


def _labelled_bars(ax: plt.Axes, y, values, color: str, height: float, text: str,
                   label: str | None = None) -> None:
    """Horizontal bars with the value written at the end of each bar."""
    ax.barh(y, values, height=height, color=color, label=label)
    for position, value in zip(y, values):
        ax.text(value + 0.01 * ax.get_xlim()[1], position, text.format(value), va="center",
                fontsize=8.5, color=TEXT_PRIMARY)


def plot_rule_coverage(table: pd.DataFrame) -> plt.Figure:
    """Share of each period's records that match a rule, earliest period on top."""
    data = table.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    ax.set_xlim(0, 1)
    _labelled_bars(ax, data.index, data["covered"], BAR_COLOR, 0.65, "{:.0%}")
    ax.set_yticks(data.index, [f"{row.period}  ({row.rules} rules)" for row in data.itertuples()])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    style_axis(ax, "No rule describes the Second Intermediate or the Ptolemaic Period",
               "Records of the period that match at least one of its rules")
    return finish(fig, "Rules: at least 5% of the period, 20 records, 5 lots, confidence 0.5 "
                       "and lift 1.5. Training records.")


def plot_missing_by_acquisition(table: pd.DataFrame) -> plt.Figure:
    """Missing region and excavation for every common acquisition method."""
    data = table[(table["factor"] == "acquisition") & (table["n_records"] >= MIN_METHOD_RECORDS)]
    data = data.sort_values("region").iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.9), dpi=150)
    ax.set_xlim(0, 105)
    _labelled_bars(ax, data.index + 0.19, data["region"], BAR_COLOR, 0.36, "{:.0f}%", "Find region")
    _labelled_bars(ax, data.index - 0.19, data["excavation"], RANGE_COLOR, 0.36, "{:.0f}%",
                   "Excavation")
    ax.set_yticks(data.index, [f"{row.group.capitalize()}  ({row.n_records:,})"
                               for row in data.itertuples()])
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    style_axis(ax, "Objects acquired through funds are far better documented than bequests",
               "Training records without this information")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    return finish(fig, f"Methods with at least {MIN_METHOD_RECORDS} records.")


def plot_lot_agreement(table: pd.DataFrame) -> plt.Figure:
    """Same-value chance for two records of one lot, observed and shuffled."""
    data = table.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    ax.set_xlim(0, 0.8)
    _labelled_bars(ax, data.index + 0.19, data["same_value_pairs"], BAR_COLOR, 0.36, "{:.2f}",
                   "Same lot")
    _labelled_bars(ax, data.index - 0.19, data["same_value_pairs_shuffled"], RANGE_COLOR, 0.36,
                   "{:.2f}", "Shuffled records")
    ax.set_yticks(data.index, data["attribute"].str.capitalize())
    style_axis(ax, "Objects of one accession lot are much more alike than chance",
               "Chance that two objects of one lot agree, mean over lots")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    return finish(fig, f"{int(data['n_lots'].iloc[0])} lots with at least 5 training records.")


def plot_ladder(table: pd.DataFrame) -> plt.Figure:
    """Macro F1 of the untuned RBF SVM for each step of the ladder."""
    data = table[table["model"] == "rbf_svm"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    ax.set_xlim(0, 0.65)
    _labelled_bars(ax, data.index, data["macro_f1"], BAR_COLOR, 0.6, "{:.2f}")
    ax.set_yticks(data.index, data["groups"].map(STEP_LABELS))
    style_axis(ax, "The find context adds the most to what the object itself tells",
               "Macro F1, mean of 15 test folds")
    return finish(fig, "Untuned RBF SVM. Always predicting New Kingdom gives 0.06.")


# File name -> (drawing function, table).
FIGURES: dict[str, tuple[Callable[[pd.DataFrame], plt.Figure], Path]] = {
    "rule_coverage": (plot_rule_coverage, PERIODS_PATH),
    "missing_by_acquisition": (plot_missing_by_acquisition, GROUPS_PATH),
    "lot_agreement": (plot_lot_agreement, AGREEMENT_PATH),
    "feature_ladder": (plot_ladder, LADDER_PATH),
}


def main() -> None:
    """Draw and save the figures."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, (plot, path) in FIGURES.items():
        fig = plot(pd.read_csv(path))
        fig.savefig(FIGURES_DIR / f"{name}.png", facecolor="white")
        plt.close(fig)
        logger.info("Saved %s.png", name)


if __name__ == "__main__":
    main()
