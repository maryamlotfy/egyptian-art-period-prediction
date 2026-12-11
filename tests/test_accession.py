"""Tests for accession.cv_group and the Task 3.8 build step. Real object numbers."""

import pandas as pd
import pytest

from accession import accession_lot, cv_group


@pytest.mark.parametrize("object_number, expected", [
    ("11.165a", "11.165"),          # parts of one object ...
    ("11.165b", "11.165"),          # ... now share one group
    ("47.123a–g", "47.123"),
    ("47.139a, b", "47.139"),
    ("1988.17k", "1988.17"),
    ("X.560c", "X.560"),
    ("30.8.859", "30.8"),           # normal three-part numbers unchanged
    ("11.150.2G-27", "11.150"),
    ("08.204.1.21", "08.204"),
    ("23.63", "23.63"),             # single-object accession: its own group
    ("O.C.922", "O.C"),             # all O.C. numbers: one group (decision)
    ("X.613.33", "X.613"),
    ("INST.1979.2.1", "INST.1979"),
])
def test_cv_group(object_number, expected):
    lot = accession_lot(pd.Series([object_number]))
    assert cv_group(lot).tolist() == [expected]


def test_cv_group_only_merges_never_splits():
    numbers = pd.Series(["11.165a", "11.165b", "30.8.1", "30.8.2", "O.C.1", "O.C.2"])
    frame = pd.DataFrame({"lot": accession_lot(numbers)})
    frame["group"] = cv_group(frame["lot"])
    assert (frame.groupby("lot")["group"].nunique() == 1).all()
    assert frame["group"].nunique() == 3


def test_add_cv_groups_reports_merges():
    from build_clean_dataset import add_cv_groups
    data = pd.DataFrame({
        "accession_lot": ["11.165a", "11.165b", "30.8", "30.8"],
        "modeling_role": ["train", "excluded", "train", "train"],
    })
    result, merges = add_cv_groups(data)
    assert result["cv_group"].tolist() == ["11.165", "11.165", "30.8", "30.8"]
    assert list(merges.index) == ["11.165"]
    assert merges.loc["11.165", "accession_lots"] == "11.165a | 11.165b"
    assert merges.loc["11.165", "n_train"] == 1
