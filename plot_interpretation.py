"""Phase 7: five figures about the final model's errors.

* ``error_confidence.png``: accuracy from the least to the most confident tenth;
* ``confusion_lots.png``: share of the largest lot in each main confusion;
* ``permutation_importance.png``: what the fitted model relies on;
* ``documentation_region.png``: recall with and without a recorded find region;
* ``range_check.png``: predictions inside the recorded range, against chance.

Input: the CSV files of the other Phase 7 scripts. Nothing is fitted.

Run from the project root:
    .venv/bin/python plot_interpretation.py
"""

import logging
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from documentation_bias import CLASS_PATH as DOCUMENTATION_PATH  # noqa: E402
from error_analysis import CONFIDENCE_PATH  # noqa: E402
from feature_importance import SUMMARY_PATH  # noqa: E402
from lot_effects import CONFUSION_LOTS_PATH, ONE_LOT_SHARE  # noqa: E402
from plot_class_distribution import (BAR_COLOR, GRID_COLOR, TEXT_PRIMARY,  # noqa: E402
                                     TEXT_SECONDARY)
from plot_evaluation import (FIGURES_DIR, GROUP_LABELS, RANGE_COLOR, finish,  # noqa: E402
                             signed, style_axis)
from range_check import SUMMARY_PATH as RANGE_PATH  # noqa: E402

# Confusions drawn in ``confusion_lots.png``.
N_CONFUSIONS: int = 15

logger = logging.getLogger(__name__)


def plot_confidence(table: pd.DataFrame) -> plt.Figure:
    """Accuracy per confidence group, least confident at the top."""
    data = table[table["confidence_group"] != "ALL"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    ax.barh(data.index, data["accuracy"], height=0.65, color=BAR_COLOR)
    for y, row in data.iterrows():
        ax.text(row["accuracy"] + 0.01, y, f"{row['accuracy']:.2f}", va="center", fontsize=8.5,
                color=TEXT_PRIMARY)
    labels = data["confidence_group"].astype(str)
    labels = labels.replace({"1": "least confident  1",
                             str(len(data)): f"most confident  {len(data)}"})
    ax.set_yticks(data.index, labels)
    ax.set_xlim(0, 1.05)
    style_axis(ax, "The model is right more often when it is more confident",
               "Accuracy in each tenth of the predictions")
    return finish(fig, "Tuned RBF SVM, out-of-fold predictions of 3 splits, ranked by margin "
                       "within each fold.")


def plot_confusion_lots(table: pd.DataFrame) -> plt.Figure:
    """Largest main confusions and how much of each comes from one lot."""
    data = table[table["main"]].head(N_CONFUSIONS).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    colors = [BAR_COLOR if one_lot else RANGE_COLOR for one_lot in data["one_lot"]]
    ax.barh(data.index, data["largest_lot_share"], height=0.65, color=colors)
    ax.axvline(ONE_LOT_SHARE, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
    for y, row in data.iterrows():
        ax.text(row["largest_lot_share"] + 0.01, y,
                f"{row['largest_lot_share']:.0%}  (lot {row['largest_lot']})", va="center",
                fontsize=8.5, color=TEXT_PRIMARY,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_yticks(data.index, [f"{row.true} → {row.predicted}  ({row.share_of_true:.0%})"
                               for row in data.itertuples()])
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    style_axis(ax, "Some confusions between periods come mostly from one accession lot",
               "Share of the confusion's errors that come from its largest lot")
    return finish(fig, "Catalogued → predicted period; in brackets: share of the catalogued "
                       "period's objects. Dark: half or more from one lot.")


def plot_importance(summary: pd.DataFrame) -> plt.Figure:
    """Drop of Macro F1 per feature group, with the standard deviation over folds."""
    data = summary[summary["level"] == "group"].sort_values("drop").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.barh(data.index, data["drop"], height=0.6, color=BAR_COLOR)
    ax.errorbar(data["drop"], data.index, xerr=data["drop_std"], fmt="none",
                ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2)
    for y, row in data.iterrows():
        label = signed(row["drop"]) if abs(row["drop"]) >= 0.0005 else "0.000"
        ax.text(max(row["drop"], 0) + row["drop_std"] + 0.006, y, label, va="center",
                fontsize=8.5, color=TEXT_PRIMARY)
    ax.axvline(0, color=GRID_COLOR, linewidth=1)
    ax.set_yticks(data.index, [GROUP_LABELS[name] for name in data["name"]])
    ax.set_xlim(-0.03, 0.36)
    style_axis(ax, "The final model relies most on the find context",
               "Drop of Macro F1 when the group's values are shuffled between objects")
    return finish(fig, "Tuned RBF SVM. Bar: mean of 15 test folds; line: one standard deviation "
                       "over the folds.")


def plot_region_recall(per_class: pd.DataFrame) -> plt.Figure:
    """Recall per period for objects with and without a recorded find region."""
    data = per_class[(per_class["flag"] == "region_recorded") & per_class["comparable"]]
    data = data.sort_values("difference").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.hlines(data.index, data["recall_no"], data["recall_yes"], color=RANGE_COLOR, linewidth=3,
              zorder=2)
    ax.scatter(data["recall_yes"], data.index, s=70, color=BAR_COLOR, zorder=3,
               label="find region recorded")
    ax.scatter(data["recall_no"], data.index, s=70, color="white", edgecolor=BAR_COLOR,
               linewidth=1.8, zorder=3, label="not recorded")
    ax.set_yticks(data.index, data["class_label"])
    ax.set_xlim(0, 1)
    style_axis(ax, "Objects with a recorded find region: better in some periods, worse in others",
               "Recall")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False, fontsize=8.5)
    return finish(fig, "Tuned RBF SVM, out-of-fold predictions of 3 splits. Prehistoric is left "
                       "out (12 objects without a region).")


def plot_ranges(summary: pd.DataFrame) -> plt.Figure:
    """Share of predictions inside the recorded range, and the chance level."""
    data = summary[summary["level"] == "range"].sort_values("objects").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
    ax.barh(data.index, data["inside_range"], height=0.6, color=BAR_COLOR)
    ax.scatter(data["by_chance"], data.index, marker="|", s=260, color=TEXT_PRIMARY, linewidth=2,
               zorder=3, label="by chance")
    for y, row in data.iterrows():
        ax.text(max(row["inside_range"], row["by_chance"]) + 0.015, y,
                f"{row['inside_range']:.0%}", va="center", fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_yticks(data.index, [f"{row.name_}  ({row.objects:,.0f})" for row in
                               data.rename(columns={"name": "name_"}).itertuples()])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    style_axis(ax, "Roughly dated objects: is the prediction inside the recorded range?",
               "Share of predictions inside the range (black mark: expected by chance)")
    return finish(fig, "Each object is predicted by models that have not seen its accession lot. "
                       "In brackets: number of objects.")


FIGURES: dict[str, tuple[Callable[[pd.DataFrame], plt.Figure], Path]] = {
    "error_confidence": (plot_confidence, CONFIDENCE_PATH),
    "confusion_lots": (plot_confusion_lots, CONFUSION_LOTS_PATH),
    "permutation_importance": (plot_importance, SUMMARY_PATH),
    "documentation_region": (plot_region_recall, DOCUMENTATION_PATH),
    "range_check": (plot_ranges, RANGE_PATH),
}


def main() -> None:
    """Draw and save the figures."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, (plot, path) in FIGURES.items():
        # Lot numbers such as 26.10 must stay text.
        fig = plot(pd.read_csv(path, dtype={"largest_lot": str, "confidence_group": str}))
        fig.savefig(FIGURES_DIR / f"{name}.png", facecolor="white")
        plt.close(fig)
        logger.info("Saved %s.png", name)


if __name__ == "__main__":
    main()
