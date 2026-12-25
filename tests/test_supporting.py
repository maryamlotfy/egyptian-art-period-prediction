"""Tests for the supporting analyses (Tasks 8.1-8.3)."""

import numpy as np
import pandas as pd
import pytest

import association_rules as ar
import collection_structure as cs
import feature_experiments as fe
import feature_ladder as fl
import missing_patterns as mp

NK, LATE = "New Kingdom", "Late Period"


# --- association_rules (8.1) ---------------------------------------------

def rule_data(n_lots=6):
    """40 flint records (all Late, spread over ``n_lots`` lots) and 60 others (New Kingdom)."""
    items = pd.DataFrame({"material=flint": [True] * 40 + [False] * 60,
                          "size=2-6 cm": [True] * 70 + [False] * 30})
    labels = pd.Series([LATE] * 40 + [NK] * 60)
    lots = pd.Series([f"a{i % n_lots}" for i in range(40)] + ["b"] * 60)
    return items, labels, lots


def test_rule_measures():
    rules = ar.period_rules(*rule_data(), LATE)
    row = rules[rules["items"] == frozenset({"material=flint"})].iloc[0]
    assert (row["records"], row["lots"], row["coverage"], row["confidence"]) == (40, 6, 1, 1)
    assert row["lift"] == pytest.approx(1 / 0.4)
    assert row["lot_confidence"] == 1 and row["lot_lift"] == pytest.approx(7 / 6)


def test_a_rule_needs_five_lots():
    assert ar.period_rules(*rule_data(n_lots=4), LATE).empty


def test_a_longer_rule_must_be_better():
    rules = pd.DataFrame({"items": [frozenset("a"), frozenset("ab"), frozenset("ac")],
                          "confidence": [0.6, 0.62, 0.7]})
    assert ar.drop_redundant(rules)["items"].tolist() == [frozenset("a"), frozenset("ac")]


def test_each_lot_has_one_vote():
    member = np.array([True] * 9 + [False])
    assert ar.lot_confidence(member, np.array(["big"] * 9 + ["small"])) == 0.5


def test_missing_values_give_no_item():
    n = 30
    train = pd.DataFrame({"primary_material": ["unknown"] * n, "object_type": ["bead"] * n,
                          "dim_max_cm": [np.nan] * n, "region_clean": [None] * n,
                          "subregion_clean": ["Abydos"] * n,
                          "credit_line_clean": ["Gift of X, 1900"] * n})
    assert set(ar.record_items(train)) == {"type=bead", "place=Abydos", "acquired=gift"}


# --- missing_patterns (8.2) ----------------------------------------------

def test_missing_rates_per_record_and_per_lot():
    missing = pd.DataFrame({"region": [True] * 8 + [False] * 2})
    groups = pd.DataFrame({"acquisition": ["gift"] * 10})
    lots = pd.Series(["big"] * 8 + ["small"] * 2)
    row = mp.rates_by_group(missing, groups, lots).iloc[0]
    assert (row["region"], row["region_lots"], row["n_lots"]) == (80, 50, 2)


def test_period_effect_inside_one_method():
    groups = pd.DataFrame({"acquisition": ["gift"] * 20, "period": [NK] * 10 + [LATE] * 10})
    missing = pd.DataFrame({"region": [True] * 10 + [False] * 10})
    assert mp.within_method(missing, groups, min_records=20)["region"].tolist() == [1.0]
    assert mp.within_method(missing, groups, min_records=21).empty


# --- collection_structure (8.3) ------------------------------------------

def test_agreement_inside_lots():
    codes, lots = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1])
    assert cs.agreement(codes, lots) == (0.5, 0.5)


def test_cube_levels_add_up():
    train = pd.DataFrame({cs.TARGET_COLUMN: [NK, NK, LATE], "region_clean": ["Thebes", None, None],
                          "primary_material_family": ["stone", "stone", "metal"]})
    cube = cs.data_cube(train)
    total = cube[(cube[["period", "material_family", "region"]] == cs.ALL).all(axis=1)]
    assert total["n_records"].tolist() == [3]
    by_period = cube[(cube["period"] != cs.ALL) & (cube["material_family"] == cs.ALL)
                     & (cube["region"] == cs.ALL)].set_index("period")["n_records"]
    assert by_period.to_dict() == {LATE: 1, NK: 2}


# --- feature_ladder (8.3) ------------------------------------------------

def test_ladder_steps_and_gains():
    assert fe.EXPERIMENTS["only_A_to_C"].exclude[0] == "D_find_context"
    assert fe.EXPERIMENTS["only_A_to_E"].exclude == ("F_documentation", "G_title_text")
    scores = pd.DataFrame([{"model": "m", "seed": 1, "fold": fold, "experiment": step,
                            "macro_f1": 0.1 * number} for fold in (1, 2)
                           for number, step in enumerate(fl.LADDER, start=1)])
    table = fl.summarize_ladder(scores)
    assert table["groups"].tolist() == ["A-C", "A-D", "A-E", "A-G"]
    assert table["gain"].tolist()[1:] == [0.1] * 3 and table["folds_better"].tolist() == [0, 2, 2, 2]
