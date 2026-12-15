"""Tests for pipeline.run_steps and the numbered run_NN_*.py scripts."""

import pytest

import analyze_missing_data
import build_clean_dataset
import build_labeled_dataset
import inventory_periods
import plot_class_distribution
import report_features
import run_01_subset
import run_02_labels
import run_03_clean
import run_04_features
from pipeline import run_steps


def test_run_steps_runs_steps_in_order():
    calls = []
    steps = [("first", lambda: calls.append(1)), ("second", lambda: calls.append(2))]
    run_steps("test stage", steps)
    assert calls == [1, 2]


def test_run_steps_stops_at_failing_step():
    calls = []

    def fail() -> None:
        raise SystemExit(1)  # what a builder does when validation fails

    steps = [("ok", lambda: calls.append("ok")), ("fails", fail),
             ("never", lambda: calls.append("never"))]
    with pytest.raises(SystemExit):
        run_steps("test stage", steps)
    assert calls == ["ok"]


def test_subset_stage_runs_unchanged_main_script():
    assert run_01_subset.SUBSET_SCRIPT.name == "main.py"
    assert run_01_subset.SUBSET_SCRIPT.is_file()


def test_label_stage_order():
    functions = [step for _, step in run_02_labels.STEPS]
    assert functions[0] is inventory_periods.main
    # The figure reads the class counts that the labelled-dataset builder writes.
    assert functions.index(build_labeled_dataset.main) < functions.index(
        plot_class_distribution.main)


def test_clean_stage_builds_before_analysing():
    functions = [step for _, step in run_03_clean.STEPS]
    assert functions == [build_clean_dataset.main, analyze_missing_data.main]


def test_feature_stage():
    assert [step for _, step in run_04_features.STEPS] == [report_features.main]


@pytest.mark.parametrize("module", [run_01_subset, run_02_labels, run_03_clean,
                                    run_04_features])
def test_steps_are_described_callables(module):
    assert module.STEPS
    for description, step in module.STEPS:
        assert description.strip()
        assert callable(step)
