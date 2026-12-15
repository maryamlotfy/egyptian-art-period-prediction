"""Tests for features.py (Phase 4)."""

import numpy as np
import pandas as pd
import pytest

from features import (DIAGNOSTIC_GROUPS, LEAKAGE_PROBES, MAIN_FEATURE_GROUPS,
                      ACQUISITION_COLUMNS, DOCUMENTATION_COLUMNS, FIND_CONTEXT_COLUMNS,
                      LEAKAGE_COLUMNS, MATERIAL_COLUMNS, GroupSpreadVocabulary, OBJECT_TYPE_COLUMNS, RECORD_METADATA_COLUMNS,
                      SIZE_COLUMNS, acquisition_transformer, documentation_transformer,
                      features_per_block, fill_missing_text, find_context_transformer,
                      gallery_labels, input_columns, is_present, leakage_probe_transformer, log10_size, material_transformer, object_type_transformer,
                      provenance_uncertain, record_metadata_transformer, size_transformer,
                      main_feature_transformer, split_multi_value,
                      title_text_transformer)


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


# --- Group B: object type ---

def _types(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(OBJECT_TYPE_COLUMNS))


@pytest.fixture
def type_data() -> pd.DataFrame:
    """2 scarabs, 2 reliefs (one a fragment), 1 model boat (rare with min_count=2)."""
    return _types([
        ("scarab", False, False),
        ("scarab", False, False),
        ("relief", True, False),
        ("relief", False, False),
        ("boat", False, True),
    ])


def test_object_type_feature_names(type_data):
    fitted = object_type_transformer(min_count=2).fit(type_data)
    assert fitted.get_feature_names_out().tolist() == [
        "object_type__object_type_relief",
        "object_type__object_type_scarab",
        "object_type__object_type_infrequent_sklearn",  # boat (1 record)
        "object_flags__object_is_fragment",
        "object_flags__object_is_model",
    ]


def test_object_type_values_and_unseen_type(type_data):
    fitted = object_type_transformer(min_count=2).fit(type_data)
    rows = fitted.transform(pd.concat([type_data.iloc[[2]],
                                       _types([("jar label", False, False)])]))
    assert rows.tolist() == [[1, 0, 0, 1, 0],   # relief fragment
                             [0, 0, 1, 0, 0]]   # never seen -> infrequent
    assert np.isfinite(rows.astype(float)).all()


def test_object_type_ignores_royal_name_flag(type_data):
    """The royal-name flag is not an input of group B (Task 4.2 decision)."""
    assert "object_name_had_royal_name" not in OBJECT_TYPE_COLUMNS
    with_flag = type_data.assign(object_name_had_royal_name=True)
    fitted = object_type_transformer(min_count=2).fit(with_flag)
    assert not any("royal" in name for name in fitted.get_feature_names_out())


# --- Group C: size ---

def _sizes(values: list) -> pd.DataFrame:
    return pd.DataFrame({SIZE_COLUMNS[0]: values})


def test_log10_size():
    result = log10_size([1, 10, 1000, np.nan, 0, -2])
    assert result[:3].tolist() == [0.0, 1.0, 3.0]
    assert np.isnan(result[3:]).all()  # missing, zero and negative -> NaN


def test_size_feature_names():
    fitted = size_transformer().fit(_sizes([1.0, 10.0, np.nan]))
    assert fitted.get_feature_names_out().tolist() == [
        "size__log10_dim_max_cm",
        "size_missing__missingindicator_dim_max_cm",
    ]


def test_size_imputes_with_fit_median_only():
    """The median comes from the fit records (log10: 0, 1, 2 -> 1), not from transform."""
    fitted = size_transformer().fit(_sizes([1.0, 10.0, 100.0, np.nan]))
    rows = fitted.transform(_sizes([1000.0, np.nan, np.nan, np.nan]))
    assert rows.tolist() == [[3.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]


def test_size_indicator_exists_without_missing_in_fit():
    """A fold with no missing size must still produce the indicator column."""
    fitted = size_transformer().fit(_sizes([1.0, 10.0]))
    rows = fitted.transform(_sizes([np.nan]))
    assert len(fitted.get_feature_names_out()) == 2
    assert rows[0, 1] == 1.0
    assert np.isfinite(rows).all()


# --- Group D: find context ---

def _context(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(FIND_CONTEXT_COLUMNS))


@pytest.fixture
def context_data() -> pd.DataFrame:
    return _context([
        ("Upper Egypt, Thebes", "Deir el-Bahri", "Temple of Hatshepsut"),
        ("Upper Egypt, Thebes", "Deir el-Bahri", "Tomb of Meketre (TT 280)"),
        ("Upper Egypt, Thebes", "Malqata", "Palace of Amenhotep III"),
        ("Memphite Region", "Lisht North", "Temple of Amenemhat I"),
        (np.nan, np.nan, np.nan),
        (np.nan, np.nan, "NP"),  # placeholder -> missing
    ])


def test_find_context_feature_names(context_data):
    fitted = find_context_transformer(min_count=2).fit(context_data)
    assert fitted.get_feature_names_out().tolist() == [
        "region__region_clean_Upper Egypt, Thebes",
        "region__region_clean_missing",
        "region__region_clean_infrequent_sklearn",       # Memphite Region (1)
        "subregion__subregion_clean_Deir el-Bahri",
        "subregion__subregion_clean_missing",
        "subregion__subregion_clean_infrequent_sklearn",  # Malqata, Lisht North
        "locale_kind__locale_kind_missing",
        "locale_kind__locale_kind_temple",
        "locale_kind__locale_kind_infrequent_sklearn",    # tomb, palace (1 each)
    ]


def test_find_context_never_uses_locale_names(context_data):
    """No feature may carry a Locale name (royal names included)."""
    fitted = find_context_transformer(min_count=1).fit(context_data)
    names = " ".join(fitted.get_feature_names_out()).lower()
    for word in ("hatshepsut", "amenhotep", "meketre", "amenemhat"):
        assert word not in names


def test_find_context_values_and_unseen(context_data):
    fitted = find_context_transformer(min_count=2).fit(context_data)
    new = _context([("Upper Egypt, Thebes", "Deir el-Bahri", "Temple of Hatshepsut"),
                    ("Nubia", "Kerma", "Unknown hill")])  # all unseen
    rows = fitted.transform(new)
    assert rows.tolist() == [[1, 0, 0, 1, 0, 0, 0, 1, 0],
                             [0, 0, 1, 0, 0, 1, 0, 0, 1]]


# --- Group E: acquisition ---

def _acquisition(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(ACQUISITION_COLUMNS))


@pytest.fixture
def acquisition_data() -> pd.DataFrame:
    return _acquisition([
        ("Rogers Fund, 1917", "MMA excavations, 1916-17", 1917.0),
        ("Rogers Fund, 1920", "MMA excavations, 1919-20", 1920.0),
        ("Gift of Helen Miller Gould, 1910", np.nan, 1910.0),
        ("Gift of Egypt Exploration Fund, 1907", "Egypt Exploration Fund excavations", 1907.0),
        ("Bequest of Theodore M. Davis, 1915", "Davis excavations, 1912", np.nan),
    ])


def test_acquisition_feature_names(acquisition_data):
    fitted = acquisition_transformer(min_count=2).fit(acquisition_data)
    assert fitted.get_feature_names_out().tolist() == [
        "acquisition_method__acquisition_method_fund",
        "acquisition_method__acquisition_method_gift",
        "acquisition_method__acquisition_method_infrequent_sklearn",  # bequest (1)
        "excavator__excavator_MMA",
        "excavator__excavator_infrequent_sklearn",  # EEF, Davis, missing (1 each)
        "accession_year__AccessionYear",
        "accession_year_missing__missingindicator_AccessionYear",
    ]


def test_acquisition_never_uses_donor_or_year_text(acquisition_data):
    """No feature name may carry a donor, a full Credit Line or a season year."""
    fitted = acquisition_transformer(min_count=1).fit(acquisition_data)
    names = " ".join(fitted.get_feature_names_out()).lower()
    for word in ("rogers", "gould", "theodore", "1917", "1916", "1912"):
        assert word not in names


def test_acquisition_values_and_fit_median(acquisition_data):
    """Missing year -> median of the fit records (1907, 1910, 1917, 1920 -> 1913.5)."""
    fitted = acquisition_transformer(min_count=2).fit(acquisition_data)
    new = _acquisition([("Rogers Fund, 1930", "MMA excavations, 1929", 1930.0),
                        (np.nan, "Petrie excavations", np.nan)])  # unseen values
    rows = fitted.transform(new)
    assert rows.tolist() == [[1, 0, 0, 1, 0, 1930.0, 0],
                             [0, 0, 1, 0, 1, 1913.5, 1]]


# --- Group F: documentation ---

def _documentation(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(DOCUMENTATION_COLUMNS))


@pytest.mark.parametrize("geography_type, expected", [
    ("From", 0.0),
    ("From|Probably from", 1.0),
    ("Said to be from", 1.0),
    ("Formerly considered made in", 1.0),
    ("(none assigned)", 0.0),
    (np.nan, 0.0),
])
def test_provenance_uncertain(geography_type, expected):
    assert provenance_uncertain(pd.Series([geography_type])).tolist() == [expected]


def test_is_present():
    values = pd.Series(["https://www.wikidata.org/wiki/Q1", np.nan, " "])
    assert is_present(values).tolist() == [1.0, 0.0, 0.0]


def test_documentation_names_and_values():
    data = _documentation([
        (True, False, 3, False, "parsed", "From"),
        (False, True, 0, False, "missing", "From|Probably from"),
        (False, np.nan, 2, True, "unlabeled_only", np.nan),
    ])
    fitted = documentation_transformer().fit(data)
    assert fitted.get_feature_names_out().tolist() == [
        "medium_flags__medium_is_uncertain",
        "medium_flags__medium_mentions_modern",
        "dim_count__dim_n_measurements",
        "dim_flags__dim_has_repeated_label",
        "dim_unlabeled__dim_unlabeled_only",
        "provenance__provenance_uncertain",
    ]
    assert fitted.transform(data).tolist() == [[1, 0, 3, 0, 0, 0],
                                               [0, 1, 0, 0, 0, 1],
                                               [0, 0, 2, 1, 1, 0]]


def test_documentation_excludes_decided_columns():
    """Task 4.6 decisions: these columns are not inputs of group F."""
    for column in ("dim_unit_assumed", "object_name_had_royal_name", "tags_clean",
                   "is_uncertain", "has_range", "Metadata Date"):
        assert column not in DOCUMENTATION_COLUMNS


# --- Group F2: record metadata (diagnostic) ---

def test_record_metadata_names_and_values():
    data = pd.DataFrame([(True, False, "https://www.wikidata.org/wiki/Q1", "Scarabs"),
                         (False, True, np.nan, np.nan)],
                        columns=list(RECORD_METADATA_COLUMNS))
    fitted = record_metadata_transformer().fit(data)
    assert fitted.get_feature_names_out().tolist() == [
        "record_flags__Is Public Domain",
        "record_flags__Is Highlight",
        "has_wikidata__has_wikidata",
        "has_tags__has_tags",
    ]
    assert fitted.transform(data).tolist() == [[1, 0, 1, 1], [0, 1, 0, 0]]


# --- Group G: title text and tags (Task 4.8) ---


def _texts(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["text", "cv_group"])


def test_group_spread_keeps_only_words_of_several_groups():
    # "meketre": 3 records, one lot; "scarab": 3 records, 3 lots.
    data = _texts([("scarab of meketre", "lot1"), ("scarab of meketre", "lot1"),
                   ("model of meketre", "lot1"), ("scarab", "lot2"), ("model", "lot3")])
    fitted = GroupSpreadVocabulary(min_count=2, min_groups=2).fit(data)
    assert fitted.get_feature_names_out().tolist() == ["model", "scarab"]
    # "of" has 3 records but only one lot, so it is dropped too.
    held_out = _texts([("scarab of meketre", None), (np.nan, None)])
    assert fitted.transform(held_out).tolist() == [[0, 1], [0, 0]]


def test_group_spread_multi_value_tags():
    data = _texts([("scarabs|human figures", "a"), ("human figures", "b"), ("scarabs", "c")])
    fitted = GroupSpreadVocabulary(min_count=2, min_groups=2, multi_value=True).fit(data)
    assert fitted.get_feature_names_out().tolist() == ["human figures", "scarabs"]
    assert fitted.transform(data).tolist() == [[1, 1], [1, 0], [0, 1]]


def test_group_spread_empty_vocabulary():
    data = _texts([("jar", "a"), (np.nan, "a")])
    fitted = GroupSpreadVocabulary(min_count=5, min_groups=1).fit(data)
    assert fitted.transform(data).shape == (2, 0)
    assert fitted.get_feature_names_out().tolist() == []


def test_title_text_transformer_names():
    data = pd.DataFrame({
        "title_text": ["scarab", "scarab of", "jar", "jar"],
        "tags_text": ["scarabs", "scarabs", np.nan, np.nan],
        "cv_group": ["a", "b", "a", "b"],
    })
    fitted = title_text_transformer(min_count=2, min_groups=2).fit(data)
    assert fitted.get_feature_names_out().tolist() == [
        "title__jar", "title__scarab", "tags__scarabs"]
    assert fitted.transform(data).tolist() == [[0, 1, 1], [0, 1, 1], [1, 0, 0], [1, 0, 0]]


# --- Group L: leakage probe (Task 4.7) ---

# Columns that reveal the period and must never be read by a model group.
TARGET_COLUMNS = ("Period", "Dynasty", "Reign", "Object Date",
                  "Object Begin Date", "Object End Date")


def test_gallery_labels():
    galleries = pd.Series([122.0, np.nan, 101.0])
    assert gallery_labels(galleries).tolist()[0::2] == ["122", "101"]
    assert pd.isna(gallery_labels(galleries)[1])


def test_leakage_probe_names_and_values():
    data = pd.DataFrame({"Gallery Number": [122.0, 122.0, np.nan, np.nan, 999.0],
                         "Is Timeline Work": [True, False, False, False, True]})
    fitted = leakage_probe_transformer(min_count=2).fit(data.iloc[:4])
    names = fitted.get_feature_names_out().tolist()
    assert names == ["gallery__gallery_122", "gallery__gallery_missing",
                     "timeline__Is Timeline Work"]
    # A gallery never seen in fit (999) gives zeros in the gallery block.
    assert fitted.transform(data).tolist() == [[1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 0],
                                               [0, 0, 1]]


@pytest.mark.parametrize("group", sorted({**MAIN_FEATURE_GROUPS, **DIAGNOSTIC_GROUPS}))
def test_model_groups_never_read_leakage_or_target(group):
    groups = {**MAIN_FEATURE_GROUPS, **DIAGNOSTIC_GROUPS}
    used = set(input_columns(groups[group]()))
    assert used.isdisjoint(LEAKAGE_COLUMNS)
    assert used.isdisjoint(TARGET_COLUMNS)


def test_leakage_probes_are_separate_from_model_groups():
    assert set(LEAKAGE_PROBES).isdisjoint(MAIN_FEATURE_GROUPS)
    assert set(LEAKAGE_PROBES).isdisjoint(DIAGNOSTIC_GROUPS)
    assert set(input_columns(leakage_probe_transformer())) == set(LEAKAGE_COLUMNS)


# --- Combined main transformer (Task 4.9) ---


def test_input_columns_handles_string_and_list_selections():
    # Group A names "materials" as a string (1-D input for CountVectorizer).
    # The Task 4.7 helper split such strings into letters; this guards it.
    columns = input_columns(material_transformer())
    assert "materials" in columns
    assert all(len(column) > 1 for column in columns)
    assert len(columns) == len(set(columns))


def test_main_transformer_never_reads_leakage_target_or_diagnostic_columns():
    used = set(input_columns(main_feature_transformer()))
    assert used.isdisjoint(LEAKAGE_COLUMNS)
    assert used.isdisjoint(TARGET_COLUMNS)
    assert used.isdisjoint(RECORD_METADATA_COLUMNS)


def test_main_transformer_has_all_main_groups_and_exclude():
    full = main_feature_transformer()
    assert [name for name, _, _ in full.transformers] == list(MAIN_FEATURE_GROUPS)
    reduced = main_feature_transformer(exclude=("G_title_text",))
    assert "G_title_text" not in [name for name, _, _ in reduced.transformers]
    assert "title_text" not in input_columns(reduced)


@pytest.mark.parametrize("exclude", [("Z_unknown",), tuple(MAIN_FEATURE_GROUPS)])
def test_main_transformer_rejects_bad_exclude(exclude):
    with pytest.raises(ValueError):
        main_feature_transformer(exclude=exclude)


def test_main_transformer_output_is_sum_of_groups(fit_data):
    # Only group A, with the default min_count (20): the 6-record table is
    # repeated 20 times so its frequent values pass. Names get the group prefix.
    data = pd.concat([fit_data] * 20, ignore_index=True)
    reduced = main_feature_transformer(exclude=tuple(g for g in MAIN_FEATURE_GROUPS
                                                     if g != "A_material"))
    fitted = reduced.fit(data)
    alone = material_transformer().fit(data)
    assert fitted.get_feature_names_out().tolist() == [
        f"A_material__{name}" for name in alone.get_feature_names_out()]
    assert np.array_equal(fitted.transform(data), alone.transform(data))
