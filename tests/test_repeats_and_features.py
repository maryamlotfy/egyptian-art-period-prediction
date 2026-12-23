"""Tests for the three-seed repeat (Task 6.4) and the feature experiments (Tasks 6.5, 6.6)."""

import numpy as np
import pandas as pd
import pytest

import feature_experiments as fe
from evaluation import METRICS, grouped_folds, random_lot_folds
from features import (DIAGNOSTIC_GROUPS, LEAKAGE_PROBES, LOCALE_COLUMN, MAIN_FEATURE_GROUPS,
                      input_columns, main_feature_transformer)
from repeat_seeds import FOREST_SIZES, SEEDS, append_rows, summarize_seeds
from tuning import configured, inner_folds


@pytest.fixture
def train():
    """60 lots of 10 records; every lot has one label (three classes)."""
    lots = np.repeat(np.arange(60), 10)
    return pd.DataFrame({"cv_group": lots.astype(str),
                         "class_label": np.array(["a", "b", "c"])[lots % 3]})


def groups_of(experiment):
    return [name for name, _, _ in fe.EXPERIMENTS[experiment].transformer().transformers]


# --- Task 6.4 -----------------------------------------------------------------

def test_the_seed_changes_the_folds_and_the_default_is_the_project_seed(train):
    def test_parts(folds):
        return [test.tolist() for _, test in folds]

    assert SEEDS[0] == 42 and len(set(SEEDS)) == 3
    assert test_parts(grouped_folds(train)) == test_parts(grouped_folds(train, 42))
    assert test_parts(grouped_folds(train, 43)) != test_parts(grouped_folds(train, 42))
    fit = grouped_folds(train, 43)[0][0]
    assert test_parts(inner_folds(train, fit, 43)) != test_parts(inner_folds(train, fit, 42))
    for fit, test in grouped_folds(train, 43):
        assert not set(train["cv_group"].iloc[fit]) & set(train["cv_group"].iloc[test])


def test_random_lot_folds_test_every_record_once_with_whole_balanced_lots(train):
    folds = random_lot_folds(train, 43, n_draws=200, min_records=10)
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(len(train)))
    for fit, test in folds:
        assert not set(fit) & set(test)
        assert not set(train["cv_group"].iloc[fit]) & set(train["cv_group"].iloc[test])
        assert train["class_label"].iloc[test].value_counts().reindex(["a", "b", "c"]).min() >= 10
    again = random_lot_folds(train, 43, n_draws=200, min_records=10)
    assert all((a[1] == b[1]).all() for a, b in zip(folds, again))  # same seed, same split


def test_another_seed_moves_large_lots_too():
    """The fault of StratifiedGroupKFold: its seed leaves large lots where they are."""
    sizes = np.arange(1, 41) * 5
    lots = np.repeat(np.arange(40), sizes)
    train = pd.DataFrame({"cv_group": lots.astype(str), "class_label": np.where(lots % 2, "a", "b")})
    pairs = []
    for seed in (43, 44):
        fold = np.empty(len(train), dtype=int)
        for number, (_, test) in enumerate(grouped_folds(train, seed)):
            fold[test] = number
        together = fold[:, None] == fold[None, :]
        pairs.append(together)
    shared = (pairs[0] & pairs[1]).sum() / pairs[0].sum()
    assert shared < 0.6


def test_random_lot_folds_reject_an_impossible_minimum(train):
    with pytest.raises(ValueError, match="No draw"):
        random_lot_folds(train, 43, n_draws=5, min_records=1000)


def test_the_seed_reaches_models_with_random_numbers():
    assert configured("random_forest", {}, 43).get_params()["model__random_state"] == 43
    assert configured("random_forest", {}).get_params()["model__random_state"] == 42
    configured("knn", {}, 43)  # has no random_state


def test_forest_sizes_include_the_phase_5_value():
    assert 500 in FOREST_SIZES


def test_summarize_seeds_ranks_within_version_and_seed():
    rows = [{"model": model, "version": "untuned", "seed": seed, "fold": fold,
             **dict.fromkeys(METRICS, score), "fit_macro_f1": 1.0}
            for model, seed, score in [("x", 1, 0.5), ("x", 2, 0.3), ("y", 1, 0.4), ("y", 2, 0.6)]
            for fold in (1, 2)]
    table = summarize_seeds(pd.DataFrame(rows)).set_index("model")
    assert table.index.tolist() == ["y", "x"]
    assert table.loc["y", ["rank_seed1", "rank_seed2"]].tolist() == [2, 1]
    assert table.loc["x", "macro_f1_mean"] == pytest.approx(0.4)


def test_append_rows_keeps_earlier_rows(tmp_path):
    path = tmp_path / "scores.csv"
    append_rows(pd.DataFrame({"a": [1]}), path)
    append_rows(pd.DataFrame({"a": [2]}), path)
    assert pd.read_csv(path)["a"].tolist() == [1, 2]


# --- Task 6.5 and 6.6: feature sets ---------------------------------------------

def test_ablations_leave_out_or_keep_exactly_one_group():
    groups = list(MAIN_FEATURE_GROUPS)
    assert groups_of("full") == groups
    for group in groups:
        assert groups_of(f"without_{group}") == [g for g in groups if g != group]
        assert groups_of(f"only_{group}") == [group]
    assert groups_of("only_A_to_D") == groups[:4]


def test_overrides_replace_in_place_or_add_at_the_end():
    groups = list(MAIN_FEATURE_GROUPS)
    assert groups_of("D_recorded_only") == groups
    assert groups_of("plus_locale_name") == [*groups, "X_locale_name"]
    assert len(MAIN_FEATURE_GROUPS) == 7  # the registry itself is not changed


def test_excluded_columns_appear_only_in_their_own_experiment():
    probes = {column for factories in (DIAGNOSTIC_GROUPS, LEAKAGE_PROBES)
              for factory in factories.values() for column in input_columns(factory())}
    probes -= set(input_columns(main_feature_transformer()))
    for name, experiment in fe.EXPERIMENTS.items():
        used = {column for _, transformer, _ in experiment.transformer().transformers
                for column in input_columns(transformer)}
        assert bool(used & probes) == (name in {"plus_F2_record_metadata",
                                                "plus_L_leakage_probe"})
        assert not used & {"Period", "Dynasty", "Reign", "Object Date", "Object Begin Date",
                           "Object End Date"}


def test_find_place_recorded_keeps_no_place_names():
    table = pd.DataFrame({"region_clean": ["Thebes", None], "subregion_clean": [None, "Lisht"],
                          "locale_clean": ["Tomb of X", None]})
    values = fe.find_place_recorded_transformer().fit_transform(table)
    assert np.asarray(values).tolist() == [[1, 0, 1], [0, 1, 0]]


def test_size_only_has_one_feature():
    values = fe.size_only_transformer().fit_transform(pd.DataFrame({"dim_max_cm": [10, np.nan]}))
    assert np.asarray(values).tolist() == [[1.0], [1.0]]


# --- Summaries ------------------------------------------------------------------

def score_table(differences):
    """Scores of ``full`` (0.5) and ``x`` (0.5 + difference) on 3 seeds x 5 folds."""
    rows = []
    for number, difference in enumerate(differences):
        for name, score in (("full", 0.5), ("x", 0.5 + difference)):
            rows.append({"model": "m", "experiment": name, "task": "6.5", "n_features": 1,
                         "seed": number // 5, "fold": number % 5, "f1_Roman": score,
                         **dict.fromkeys(METRICS, score)})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("differences, clear", [
    ([-0.1] * 15, True),
    (([-0.1] * 4 + [0.1]) * 3, True),              # 12 of 15, every seed negative
    (([-0.1] * 3 + [0.1] * 2) * 3, False),         # only 9 of 15
    ([-0.1] * 10 + [-0.1, -0.1, 0.9, 0.9, 0.9], False),  # one seed disagrees
    ([0.0] * 15, False),
])
def test_clear_needs_agreement_over_seeds_and_folds(differences, clear):
    summary = fe.summarize_experiments(score_table(differences)).set_index("experiment")
    assert summary.loc["x", "clear"] == clear
    assert summary.loc["x", "difference"] == pytest.approx(np.mean(differences), abs=1e-4)
    assert not summary.loc["full", "clear"]


def test_class_differences_compare_with_full():
    table = fe.class_differences(score_table([-0.2] * 15)).set_index("experiment")
    assert table.loc["x", "class_label"] == "Roman"
    assert table.loc["x", "difference"] == pytest.approx(-0.2)


def test_find_spot_status_uses_the_training_part_of_the_same_seed():
    train = pd.DataFrame({"Object ID": [1, 2, 3, 4],
                          LOCALE_COLUMN: ["Tomb A", "Tomb A", "various", "Tomb B"]})
    predictions = pd.DataFrame({"Object ID": [1, 2, 3, 4] * 2, "seed": [1] * 4 + [2] * 4,
                                "fold": [1, 2, 1, 2, 1, 1, 2, 2]})
    assert fe.find_spot_status(predictions, train).tolist() == [
        "seen", "seen", "unknown", "new", "new", "new", "unknown", "new"]


def test_find_spot_recall_is_computed_within_classes():
    n = fe.MIN_FIND_SPOT_RECORDS
    truth = ["Roman"] * 2 * n + ["Prehistoric"] * n
    status = pd.Series(["seen"] * n + ["new"] * n + ["seen"] * n)
    predicted = ["Roman"] * n + ["Roman", "x"] * (n // 2) + ["Prehistoric"] * n
    data = pd.DataFrame({"true": truth, **{model: predicted for model in fe.EXPERIMENT_MODELS}})
    table = fe.find_spot_recall(data, status)
    table = table[table["model"] == "linear_svm"].set_index("class_label")
    assert table.loc["Roman", "seen_minus_new"] == 0.5
    assert not table.loc["Prehistoric", "comparable"]  # no "new" records
    assert table.loc["ALL (class mean)", "seen_minus_new"] == 0.5
