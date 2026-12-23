"""Tests for Phase 7, second batch (Tasks 7.4-7.6)."""

import pandas as pd
import pytest

import confident_errors as ce
import documentation_bias as db
import name_check as nc
import range_check as rc

NK, LATE, PTOLEMAIC, ROMAN = "New Kingdom", "Late Period", "Ptolemaic Period", "Roman Period"


def dated(start, end, text="", open_bound=False):
    return pd.Series({"era_start": start, "era_end": end, "period_corrected": text,
                      "has_open_bound": open_bound})


# --- documentation_bias (7.4) --------------------------------------------

def test_recall_is_compared_inside_a_period_and_per_lot():
    rows = [(i, NK, True, "big", True) for i in range(30)]       # recorded: 30 of 32 right
    rows += [(100 + i, NK, False, "small", True) for i in range(2)]
    rows += [(200 + i, NK, i < 10, "other", False) for i in range(20)]
    data = pd.DataFrame(rows, columns=["Object ID", "true", "correct", "lot", "flag"])
    row = db.recall_by_flag(data, "flag").set_index("class_label").loc[NK]
    assert row[["objects_yes", "objects_no", "lots_yes"]].tolist() == [32, 20, 2]
    assert row["recall_yes"] == pytest.approx(30 / 32, abs=1e-4) and row["recall_no"] == 0.5
    assert row["lot_recall_yes"] == 0.5 and row["lot_difference"] == 0  # one lot right, one wrong
    assert bool(row["comparable"])


def test_only_comparable_periods_enter_the_summary():
    table = pd.DataFrame({"flag": ["f"] * 3, "comparable": [True, True, False],
                          "recall_yes": [0.6, 0.4, 1.0], "recall_no": [0.4, 0.5, 0.0],
                          "difference": [0.2, -0.1, 1.0], "lot_difference": [0.1, 0.1, 1.0]})
    row = db.summarize_flags(table).iloc[0]
    assert (row["periods"], row["difference"], row["periods_yes_better"]) == (2, 0.05, 1)


# --- range_check (7.5) ---------------------------------------------------

def test_allowed_classes_of_ranges_and_open_bounds():
    assert rc.allowed_classes(dated(LATE, PTOLEMAIC)) == (LATE, PTOLEMAIC)
    assert rc.allowed_classes(dated(LATE, LATE, "Late Period or later", True)) == (
        LATE, PTOLEMAIC, ROMAN)
    assert rc.allowed_classes(dated("Predynastic", "Predynastic", "Predynastic or earlier",
                                    True)) == ("Prehistoric", "Predynastic")
    # The First Intermediate Period is not a class.
    assert rc.allowed_classes(dated("Old Kingdom", "First Intermediate Period")) == (
        "Old Kingdom",)


def test_only_models_that_have_not_seen_the_lot_are_used():
    plan = rc.unseen_folds(pd.Series(["known", "new"]), {"known": 3})
    assert plan.loc[plan["position"] == 0, ["fold", "weight"]].to_numpy().tolist() == [[3, 1]]
    new = plan[plan["position"] == 1]
    assert sorted(new["fold"]) == [1, 2, 3, 4, 5] and new["weight"].sum() == pytest.approx(1)


def test_range_summary_counts_hits_and_chance():
    data = pd.DataFrame({"Object ID": [1, 2], "weight": 1.0, "predicted": [LATE, NK],
                         "allowed": [(LATE, PTOLEMAIC), (LATE, PTOLEMAIC)],
                         "range": "Late Period to Ptolemaic Period", "label_group": "multi_era",
                         "lot": ["a", "b"]})
    row = rc.summarize_ranges(data).iloc[0]
    assert row["inside_range"] == 0.5 and row["by_chance"] == 0.5
    assert row["always_new_kingdom"] == 0 and row["classes_allowed"] == 2


# --- confident_errors (7.6) ----------------------------------------------

def predictions(rows):
    data = pd.DataFrame(rows, columns=["Object ID", "true", "predicted", "lot",
                                       "confidence_rank"])
    data = pd.concat([data.assign(seed=seed) for seed in (1, 2, 3)], ignore_index=True)
    return data.assign(correct=data["true"] == data["predicted"])


def test_selection_is_ranked_and_limited_per_lot():
    data = predictions([(1, NK, LATE, "a", 0.9), (2, NK, LATE, "a", 0.8), (3, NK, LATE, "a", 0.7),
                        (4, NK, ROMAN, "b", 0.6), (5, NK, NK, "c", 1.0)])
    assert ce.select_errors(data)["Object ID"].tolist() == [1, 2, 4]


def test_objects_with_changing_answers_are_not_selected():
    data = predictions([(1, NK, LATE, "a", 0.9)])
    data.loc[0, "predicted"] = ROMAN
    assert ce.select_errors(data).empty


def test_review_entries_survive_a_new_run(tmp_path):
    path = tmp_path / "review.csv"
    pd.DataFrame({"number": [1], "Object ID": [7], "verdict": ["label"], "note": [""]}).to_csv(
        path, index=False)
    table = ce.review_table(pd.Series([5, 7]), path)
    assert table["verdict"].tolist() == ["", "label"]
    with pytest.raises(ValueError, match="no longer selected"):
        ce.review_table(pd.Series([5]), path)


def test_image_lookup_uses_the_file_and_survives_no_connection(tmp_path, monkeypatch):
    path = tmp_path / "images.csv"
    pd.DataFrame({"Object ID": [1, 2], "image": ["http://x/1.jpg", ""]}).to_csv(path, index=False)

    def offline(object_id):
        assert object_id == 3  # objects in the file are not asked again
        raise TimeoutError
    monkeypatch.setattr(ce, "fetch_image", offline)
    assert ce.image_addresses(pd.Series([1, 2, 3]), path) == {1: "http://x/1.jpg", 2: ""}


def test_a_card_escapes_catalogue_text():
    row = pd.Series({"Object ID": 1, "true": NK, "predicted": LATE, "confidence": 0.9, "lot": "a",
                     **dict.fromkeys(ce.SHOWN_COLUMNS, "<b>x</b>")})
    html = ce.card(1, row, [{"id": 2, "name": "bead", "period": LATE}], "")
    assert "<b>x</b>" not in html and "&lt;b&gt;x" in html and "No free image" in html


# --- name_check (after 7.6) ----------------------------------------------

def test_names_are_counted_and_removed_as_whole_words():
    train = pd.DataFrame({
        "title_text": pd.array(["relief of neferu", "neferu", "neferure bead", None], "string"),
        "class_label": [NK, NK, NK, LATE], "cv_group": ["a", "b", "b", "c"]})
    names = frozenset({"neferu"})
    assert nc.count_names(train, names).iloc[0].tolist() == ["neferu", NK, 2, 2]
    cleaned = nc.without_names(train, names)["title_text"]
    assert cleaned.isna().tolist() == [False, True, False, True]
    assert cleaned.dropna().tolist() == ["relief of", "neferure bead"]
    assert train["title_text"].iloc[1] == "neferu"  # the input is unchanged


def test_every_review_verdict_is_allowed():
    if not ce.REVIEW_PATH.exists():
        pytest.skip("review file not made yet")
    verdicts = pd.read_csv(ce.REVIEW_PATH)["verdict"].dropna()
    assert set(verdicts) <= set(ce.VERDICTS)
