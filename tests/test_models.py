"""Tests for models.py (Phase 5 model factories)."""

import pytest
from sklearn.dummy import DummyClassifier

from features import (LEAKAGE_COLUMNS, MAIN_FEATURE_GROUPS, RECORD_METADATA_COLUMNS,
                      input_columns)
from models import MODELS, majority_baseline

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
