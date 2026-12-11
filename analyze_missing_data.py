"""Phase 3, Task 3.7: investigate missing data in the training records.

Questions:

1. How much of each column is missing, including *hidden* missing values
   (placeholders such as "various", "Undetermined", or a value made only of
   "|" separators)?
2. For the columns that Phase 4 may turn into features, does missingness
   depend on the class? If it does, "is this value missing?" carries
   information about the period: documentation bias, which a model can learn.

Association between a missing-value indicator and the class is measured
with Cramér's V (0 = no association, 1 = the indicator determines the class
grouping completely).

This script only describes; it changes no data. How missing values become
features is decided in Phase 4 (inside the cross-validation folds).

Outputs:
    ``outputs/missing_by_column.csv``: every original column, % missing.
    ``outputs/missing_by_class.csv``: candidate feature sources, % missing per
        class and Cramér's V.
    ``outputs/figures/missing_by_class.png``: heatmap of the same table.

Run from the project root (after build_clean_dataset.py):
    .venv/bin/python analyze_missing_data.py
"""

import logging
import re

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402

from config import OUTPUT_DIR, PROCESSED_DIR  # noqa: E402
from period_mapping import CLASSES  # noqa: E402

CLEAN_PATH = PROCESSED_DIR / "egyptian_clean.csv"
BY_COLUMN_PATH = OUTPUT_DIR / "missing_by_column.csv"
BY_CLASS_PATH = OUTPUT_DIR / "missing_by_class.csv"
FIGURE_PATH = OUTPUT_DIR / "figures" / "missing_by_class.png"

# Number of original Met columns at the start of egyptian_clean.csv.
N_ORIGINAL_COLUMNS = 54

# Values that look present but carry no information (compared case-insensitively
# after stripping). Found by inspecting the training records.
PLACEHOLDERS: frozenset[str] = frozenset({"various", "undetermined", "unknown", "n.a."})
_SEPARATORS_ONLY_RE = re.compile(r"^[\s|]*$")

# Candidate Phase 4 feature sources: name -> (column, how "missing" is defined).
#   "na": the value is missing or a placeholder.
#   "unknown": the extractor returned "unknown" (Tasks 3.2–3.3).
FEATURE_SOURCES: dict[str, tuple[str, str]] = {
    "object type (A/B)": ("object_type", "unknown"),
    "primary material (A)": ("primary_material", "unknown"),
    "size, dim_max_cm (C)": ("dim_max_cm", "na"),
    "weight (C)": ("weight_g", "na"),
    "Region (D)": ("region_clean", "na"),
    "Subregion (D)": ("subregion_clean", "na"),
    "Excavation (D)": ("excavation_clean", "na"),
    "Locale (D)": ("locale_clean", "na"),
    "Locus (D)": ("locus_clean", "na"),
    "Credit Line (E)": ("credit_line_clean", "na"),
    "AccessionYear (E)": ("AccessionYear", "na"),
    "Tags (F)": ("tags_clean", "na"),
    "Gallery Number (leakage?)": ("Gallery Number", "na"),
}

# Sequential single-hue ramp for the heatmap (light = little missing).
HEATMAP_CMAP = "Blues"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"

logger = logging.getLogger(__name__)


def is_missing(values: pd.Series) -> pd.Series:
    """True where a value is missing, a placeholder, or only "|" separators.

    Example:
        >>> is_missing(pd.Series(["Thebes", None, "various", "||", " "])).tolist()
        [False, True, True, True, True]
    """
    text = values.astype("string").str.strip()
    hidden = (text.str.lower().isin(PLACEHOLDERS)
              | text.str.match(_SEPARATORS_ONLY_RE))
    return (values.isna() | hidden.fillna(False)).astype(bool)


def missing_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per :data:`FEATURE_SOURCES` entry (True = missing)."""
    indicators = {}
    for name, (column, rule) in FEATURE_SOURCES.items():
        if rule == "unknown":
            indicators[name] = data[column].eq("unknown")
        else:
            indicators[name] = is_missing(data[column])
    return pd.DataFrame(indicators, index=data.index)


def column_missingness(data: pd.DataFrame) -> pd.DataFrame:
    """% missing per column: true NaN, hidden (placeholder), and total.

    Returns:
        One row per column, sorted by ``pct_missing_total``, with
        ``pct_nan``, ``pct_hidden``, ``pct_missing_total`` and ``n_unique``.
    """
    rows = {}
    for column in data.columns:
        nan = data[column].isna()
        total = is_missing(data[column])
        rows[column] = {
            "pct_nan": 100 * nan.mean(),
            "pct_hidden": 100 * (total & ~nan).mean(),
            "pct_missing_total": 100 * total.mean(),
            "n_unique": int(data.loc[~total, column].nunique()),
        }
    table = pd.DataFrame.from_dict(rows, orient="index").round(1)
    table.index.name = "column"
    return table.sort_values(["pct_missing_total", "n_unique"])


def cramers_v(indicator: pd.Series, labels: pd.Series) -> float:
    """Cramér's V between a boolean indicator and a categorical label.

    V = sqrt(chi² / (n · (min(rows, columns) − 1))). Returns 0.0 when the
    indicator is constant (no association can be measured).
    """
    table = pd.crosstab(indicator, labels)
    if min(table.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def missingness_by_class(indicators: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """% missing per class for each indicator, plus overall % and Cramér's V.

    Returns:
        One row per indicator; columns ``all``, one per class in
        chronological order, and ``cramers_v``.
    """
    by_class = (indicators.groupby(labels).mean() * 100).reindex(CLASSES).T
    by_class.insert(0, "all", indicators.mean() * 100)
    by_class = by_class.round(1)
    by_class["cramers_v"] = [round(cramers_v(indicators[c], labels), 2) for c in indicators]
    by_class.index.name = "feature_source"
    return by_class


def plot_missingness_heatmap(by_class: pd.DataFrame) -> plt.Figure:
    """Heatmap: feature sources (rows) × classes (columns), % missing.

    Each cell is labelled with its value (a static image has no tooltip);
    Cramér's V is written to the right of each row.
    """
    values = by_class[list(CLASSES)].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
    image = ax.imshow(values, cmap=HEATMAP_CMAP, vmin=0, vmax=100, aspect="auto")

    for (row, col), value in np.ndenumerate(values):
        ax.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=7.5,
                color="white" if value >= 60 else TEXT_PRIMARY)
    for row, v in enumerate(by_class["cramers_v"]):
        ax.text(len(CLASSES) - 0.3, row, f"V = {v:.2f}", va="center",
                fontsize=8, color=TEXT_SECONDARY)

    ax.set_xticks(range(len(CLASSES)), [c.replace(" Period", "") for c in CLASSES],
                  rotation=35, ha="right", fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_yticks(range(len(by_class)), by_class.index, fontsize=8.5, color=TEXT_PRIMARY)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-0.5, len(CLASSES) + 0.9)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("% of the class's training records missing", fontsize=8,
                       color=TEXT_SECONDARY)
    colorbar.ax.tick_params(labelsize=7.5, colors=TEXT_SECONDARY, length=0)
    colorbar.outline.set_visible(False)
    ax.set_title("Missing values by class (training records; V = Cramér's V with the class)",
                 loc="left", fontsize=11, color=TEXT_PRIMARY, pad=12)
    fig.tight_layout()
    return fig


def main() -> None:
    """Run the analysis on the training records and save the outputs."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = pd.read_csv(CLEAN_PATH, low_memory=False)
    train = data[data["modeling_role"] == "train"]
    logger.info("Training records: %d", len(train))

    by_column = column_missingness(train.iloc[:, :N_ORIGINAL_COLUMNS])
    logger.info("Missing values per original column (%%):\n%s", by_column.to_string())

    by_class = missingness_by_class(missing_indicators(train), train["class_label"])
    logger.info("Missing values per class (%%) and Cramér's V:\n%s", by_class.to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_PATH.parent.mkdir(exist_ok=True)
    by_column.to_csv(BY_COLUMN_PATH)
    by_class.to_csv(BY_CLASS_PATH)
    figure = plot_missingness_heatmap(by_class)
    figure.savefig(FIGURE_PATH, bbox_inches="tight")
    logger.info("Saved %s, %s, %s", BY_COLUMN_PATH.name, BY_CLASS_PATH.name, FIGURE_PATH.name)


if __name__ == "__main__":
    main()
