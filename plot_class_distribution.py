"""Phase 2, Task 2.6: figure of training records per class.

Reads ``outputs/class_distribution.csv`` (written by build_labeled_dataset.py)
and saves ``outputs/figures/class_distribution.png`` for the report.

Run from the project root:
    .venv/bin/python plot_class_distribution.py
"""

import logging

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config import OUTPUT_DIR  # noqa: E402

DISTRIBUTION_PATH = OUTPUT_DIR / "class_distribution.csv"
FIGURE_PATH = OUTPUT_DIR / "figures" / "class_distribution.png"

# One series, so one colour (reference palette, categorical slot 1).
BAR_COLOR = "#257de0"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e5e5e5"

logger = logging.getLogger(__name__)


def plot_class_distribution(distribution: pd.DataFrame) -> plt.Figure:
    """Horizontal bar chart of training records per class.

    Classes run top-to-bottom in chronological order. Each bar is labelled
    with its count and share, because a static image has no hover tooltip.

    Args:
        distribution: Indexed by class, with ``n_records`` and ``pct_records``.

    Returns:
        The matplotlib Figure.
    """
    data = distribution.iloc[::-1]  # barh draws bottom-up; keep oldest on top
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    bars = ax.barh(data.index, data["n_records"], height=0.72, color=BAR_COLOR)

    for bar, (n, pct) in zip(bars, data[["n_records", "pct_records"]].itertuples(index=False)):
        ax.text(bar.get_width() + 120, bar.get_y() + bar.get_height() / 2,
                f"{n:,}  ({pct:.1f}%)", va="center", fontsize=8.5, color=TEXT_PRIMARY)

    total = int(distribution["n_records"].sum())
    ax.set_title(f"Training records per class (n = {total:,}, 11 classes)",
                 loc="left", fontsize=11, color=TEXT_PRIMARY, pad=12)
    ax.set_xlabel("Records", color=TEXT_SECONDARY, fontsize=9)
    ax.set_xlim(0, distribution["n_records"].max() * 1.22)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.5, length=0)
    ax.tick_params(axis="y", colors=TEXT_PRIMARY)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    fig.text(0.01, 0.01,
             "Certain single-period records only. Source: The Met Open Access, Egyptian Art.",
             fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def main() -> None:
    """Draw and save the class-distribution figure."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    distribution = pd.read_csv(DISTRIBUTION_PATH, index_col="class_label")
    fig = plot_class_distribution(distribution)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, facecolor="white")
    logger.info("Saved %s", FIGURE_PATH.relative_to(OUTPUT_DIR.parent))


if __name__ == "__main__":
    main()
