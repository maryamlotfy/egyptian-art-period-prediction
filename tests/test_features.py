"""Tests for features.py (Phase 4)."""

import numpy as np
import pandas as pd
import pytest

from features import (MATERIAL_COLUMNS, features_per_block, fill_missing_text,
                      material_transformer, split_multi_value)


def _materials(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(MATERIAL_COLUMNS))


@pytest.fixture
def fit_data() -> pd.DataFrame:
    """3 faience, 2 limestone, 1 wool (rare with min_count=2)."""
    return _materials([
        ("faience", "faience", "faience", 1),
        ("faience", "faience", "faience|paint", 2),
        ("faience", "faience", "faience|paint", 2),
        ("limestone", "stone", "limestone|paint", 2),
        ("limestone", "stone", "limestone", 1),
        ("wool", "textile", "wool", 1),
    ])


def test_split_multi_value():
    assert split_multi_value("wood|mud|paint") == ["wood", "mud", "paint"]
    assert split_multi_value("") == []


def test_fill_missing_text():
    values = pd.Series(["wood", np.nan, None, pd.NA])
    assert fill_missing_text(values).tolist() == ["wood", "", "", ""]


def test_material_feature_names(fit_data):
    fitted = material_transformer(min_count=2).fit(fit_data)
    assert fitted.get_feature_names_out().tolist() == [
        "material__primary_material_faience",
        "material__primary_material_limestone",
        "material__primary_material_infrequent_sklearn",  # wool (1 record)
        "material_family__primary_material_family_faience",
        "material_family__primary_material_family_stone",
        "material_family__primary_material_family_infrequent_sklearn",
        "contains__faience",
        "contains__limestone",
        "contains__paint",  # wool (1 record) gets no multi-hot column
        "n_materials__n_materials",
    ]


def test_material_values(fit_data):
    fitted = material_transformer(min_count=2).fit(fit_data)
    row = fitted.transform(fit_data.iloc[[1]])[0]
    assert row.tolist() == [1, 0, 0, 1, 0, 0, 1, 0, 1, 2]


def test_unseen_and_missing_values_do_not_fail(fit_data):
    """A test-fold material never seen in fit goes to "infrequent"; a missing list gives zeros."""
    fitted = material_transformer(min_count=2).fit(fit_data)
    new = _materials([("obsidian", "stone", "obsidian|paint", 2),
                      ("unknown", "unknown", np.nan, 0)])
    rows = fitted.transform(new)
    assert rows[0].tolist() == [0, 0, 1, 0, 1, 0, 0, 0, 1, 2]
    assert rows[1].tolist() == [0, 0, 1, 0, 0, 1, 0, 0, 0, 0]


def test_fit_learns_only_from_fit_data(fit_data):
    """Records seen only in transform must not change the learned columns."""
    fitted = material_transformer(min_count=2).fit(fit_data)
    before = fitted.get_feature_names_out().tolist()
    fitted.transform(_materials([("wool", "textile", "wool", 1)] * 50))
    assert fitted.get_feature_names_out().tolist() == before


def test_output_is_dense_numeric(fit_data):
    matrix = material_transformer(min_count=2).fit_transform(fit_data)
    assert isinstance(matrix, np.ndarray)
    assert np.isfinite(matrix).all()


def test_features_per_block():
    names = ["material__a", "material__b", "contains__paint", "n_materials__n_materials"]
    assert features_per_block(names).to_dict() == {"material": 2, "contains": 1, "n_materials": 1}


def test_unseen_value_without_infrequent_column_gives_zeros():
    """Edge case: if no category was rare during fit there is no "infrequent"
    column, so an unseen category becomes all zeros in that block."""
    fit_part = _materials([("faience", "faience", "faience", 1)] * 2
                          + [("limestone", "stone", "limestone", 1)] * 2)
    fitted = material_transformer(min_count=2).fit(fit_part)
    row = fitted.transform(_materials([("obsidian", "stone", "obsidian", 1)]))[0]
    assert row.tolist() == [0, 0, 0, 1, 0, 0, 1]
