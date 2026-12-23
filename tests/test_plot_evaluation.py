"""Tests for the Phase 6 figures (Task 6.7)."""

import matplotlib.pyplot as plt
import pandas as pd

import plot_evaluation as pe
from evaluation import CLASSES
from features import MAIN_FEATURE_GROUPS
from tuning import GRIDS


def texts(fig):
    return [text.get_text() for text in fig.axes[0].texts]


def test_every_model_and_feature_group_has_a_label():
    assert set(pe.MODEL_LABELS) == set(GRIDS)
    assert set(pe.GROUP_LABELS) == set(MAIN_FEATURE_GROUPS)


def test_signed_rounds_halves_away_from_zero():
    assert [pe.signed(value) for value in (-0.0375, 0.0375, 0.001)] == ["-0.038", "+0.038",
                                                                       "+0.001"]


def test_confusion_shows_percent_of_the_true_class_and_hides_small_values():
    counts = pd.DataFrame(0, index=CLASSES, columns=CLASSES)
    for label in CLASSES:
        counts.loc[label, label] = 1000
    counts.loc[CLASSES[0], CLASSES[1]] = 3000  # 25% stay, 75% go to the second class
    counts.loc[CLASSES[2], CLASSES[1]] = 5     # below 1%: no label
    fig = pe.plot_confusion(counts)
    assert sorted(texts(fig)) == sorted(["25", "75", *["100"] * (len(CLASSES) - 1)])
    plt.close(fig)


def test_f1_by_period_keeps_the_chronological_order_from_the_top():
    table = pd.DataFrame({"class_label": CLASSES, "f1": 0.5, "f1_min": 0.4, "f1_max": 0.6,
                          "support": 1200})
    fig = pe.plot_f1_by_period(table)
    labels = [label.get_text() for label in fig.axes[0].get_yticklabels()]
    assert labels[::-1] == [f"{label}  (1,200)" for label in CLASSES]
    plt.close(fig)
