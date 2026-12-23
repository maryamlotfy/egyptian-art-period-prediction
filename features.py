"""Phase 4: feature groups for period prediction.

Each feature group (A. material, B. object type, ...) is built by a function
that returns an **unfitted** scikit-learn transformer. Nothing here looks at
the data when the module is imported or when a transformer is created:

* ``fit`` learns from the training fold only (for example which materials
  are frequent enough to get their own column);
* ``transform`` applies what was learned to any records, including test
  records that contain values never seen during ``fit``.

This is why features are not saved as a ready-made table: the transformers
are placed inside the model pipeline (Phase 5) so that every
cross-validation fold fits them again on its own training part. Fitting them
on all records first would leak information from the test folds.

Implemented groups:
    A. Material (Task 4.1): :func:`material_transformer`.
    B. Object type (Task 4.2): :func:`object_type_transformer`.
    C. Size (Task 4.3): :func:`size_transformer`.
    D. Find context (Task 4.4): :func:`find_context_transformer`.
    E. Acquisition (Task 4.5): :func:`acquisition_transformer`.
    F. Documentation (Task 4.6): :func:`documentation_transformer`.
    F2. Record metadata, diagnostic only (Task 4.6):
        :func:`record_metadata_transformer`.
    G. Title text and tags (Task 4.8): :func:`title_text_transformer`.
    L. Leakage probe, never in a model except the Phase 6 leakage
       experiment (Task 4.7): :func:`leakage_probe_transformer`.

Combined (Task 4.9): :func:`main_feature_transformer` joins the groups of
:data:`MAIN_FEATURE_GROUPS` (A-G) for the main model. F2 and L are kept in
separate registries (:data:`DIAGNOSTIC_GROUPS`, :data:`LEAKAGE_PROBES`).
Scaling is not done here: models that need it (KNN, SVM, neural network)
add it in their own pipeline (Phase 5).
"""

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from acquisition import acquisition_methods, excavators
from locale_kinds import locale_kinds

# A category (or a material in the material list) needs at least this many
# records in the training fold to get its own feature. Rarer values are
# grouped as "infrequent" (one-hot) or dropped (multi-hot). 20 is a starting
# value; it can be tuned as a hyperparameter in Phase 6.
MIN_CATEGORY_COUNT: int = 20

# Separator between values in multi-value columns (Phase 3, e.g. "wood|paint").
MULTI_VALUE_SEPARATOR: str = "|"

# --- Group A: material (source columns from Phase 3, Task 3.3) ---
PRIMARY_MATERIAL_COLUMN = "primary_material"
MATERIAL_FAMILY_COLUMN = "primary_material_family"
MATERIAL_LIST_COLUMN = "materials"
MATERIAL_COUNT_COLUMN = "n_materials"
MATERIAL_COLUMNS: tuple[str, ...] = (
    PRIMARY_MATERIAL_COLUMN,
    MATERIAL_FAMILY_COLUMN,
    MATERIAL_LIST_COLUMN,
    MATERIAL_COUNT_COLUMN,
)

# --- Group B: object type (source columns from Phase 3, Task 3.2) ---
OBJECT_TYPE_COLUMN = "object_type"
OBJECT_FLAG_COLUMNS: tuple[str, ...] = ("object_is_fragment", "object_is_model")
OBJECT_TYPE_COLUMNS: tuple[str, ...] = (OBJECT_TYPE_COLUMN, *OBJECT_FLAG_COLUMNS)
# Not used in group B: ``object_name_had_royal_name`` describes an inscription,
# not the object type; it is considered with the royal-name questions in
# group F (Task 4.6, student decision).

# --- Group C: size (source column from Phase 3, Task 3.4) ---
SIZE_COLUMN = "dim_max_cm"
SIZE_COLUMNS: tuple[str, ...] = (SIZE_COLUMN,)
# Not used in group C (student decision, Task 4.3): ``weight_g`` (98.5%
# missing in training), the single dimensions (height, width ... 58–94%
# missing), and the parsing columns (``dim_n_measurements``,
# ``dim_unit_assumed``, ``dim_has_repeated_label``, ``dim_parse_status``),
# which describe the documentation and are left for group F.

# --- Group D: find context (source columns from Phase 3, Task 3.1) ---
REGION_COLUMN = "region_clean"
SUBREGION_COLUMN = "subregion_clean"
LOCALE_COLUMN = "locale_clean"
FIND_CONTEXT_COLUMNS: tuple[str, ...] = (REGION_COLUMN, SUBREGION_COLUMN, LOCALE_COLUMN)
# Category given to a missing value, so "find spot unknown" is a feature.
MISSING_CATEGORY = "missing"
# Not used in group D (student decision, Task 4.4): the Locale *name* (a
# lookup table for the period, often containing a royal name; tested as a
# separate experiment in Phase 6), Locus (73% missing, near-unique), Country
# (99.5% Egypt), City/State/County/River (empty). Excavation is used in
# group E (Task 4.5).

# --- Group E: acquisition (source columns from Phase 3 and the raw data) ---
CREDIT_LINE_COLUMN = "credit_line_clean"
EXCAVATION_COLUMN = "excavation_clean"
ACCESSION_YEAR_COLUMN = "AccessionYear"
ACQUISITION_COLUMNS: tuple[str, ...] = (CREDIT_LINE_COLUMN, EXCAVATION_COLUMN,
                                        ACCESSION_YEAR_COLUMN)
# Not used in group E (student decision, Task 4.5): the full Credit Line and
# donor names (58 of the 106 Credit Lines with >= 20 training records come
# from a single accession lot, so they work as a lot identifier), and the
# full Excavation value (its season year is close to a lot identifier; the
# year of arrival is already in AccessionYear).

# --- Group F: documentation (source columns from Phase 3, Tasks 3.1, 3.3, 3.4) ---
MEDIUM_FLAG_COLUMNS: tuple[str, ...] = ("medium_is_uncertain", "medium_mentions_modern")
DIM_COUNT_COLUMN = "dim_n_measurements"
DIM_FLAG_COLUMNS: tuple[str, ...] = ("dim_has_repeated_label",)
DIM_STATUS_COLUMN = "dim_parse_status"
GEOGRAPHY_TYPE_COLUMN = "geography_type_clean"
DOCUMENTATION_COLUMNS: tuple[str, ...] = (*MEDIUM_FLAG_COLUMNS, DIM_COUNT_COLUMN,
                                          *DIM_FLAG_COLUMNS, DIM_STATUS_COLUMN,
                                          GEOGRAPHY_TYPE_COLUMN)
# Geography Type words that say the find spot is not certain
# ("Probably from", "Said to be from", "Formerly considered made in").
PROVENANCE_UNCERTAIN_PATTERN = r"probably|possibly|said to be|presumably|reportedly|formerly"
# Only this status of dim_parse_status is used: "missing" and
# "no_measurement" are exactly the size-missing indicator of group C.
DIM_UNLABELED_STATUS = "unlabeled_only"
# Not used in group F (student decision, Task 4.6): ``dim_unit_assumed`` (all
# 139 training records come from one accession lot), ``object_name_had_royal_name``
# (royal names must not reveal the period; 100 records, V = 0.03), Tags
# (subject content, including "MK-Kings" and royal names: Task 4.8),
# Metadata Date (date of a database update), and every column derived from
# Period (``is_uncertain``, ``has_range`` ...), which is the target.

# --- Group F2: record metadata (diagnostic group, not in the main model) ---
RECORD_FLAG_COLUMNS: tuple[str, ...] = ("Is Public Domain", "Is Highlight")
WIKIDATA_COLUMN = "Object Wikidata URL"
TAGS_COLUMN = "tags_clean"
RECORD_METADATA_COLUMNS: tuple[str, ...] = (*RECORD_FLAG_COLUMNS, WIKIDATA_COLUMN, TAGS_COLUMN)

# --- Group G: title text and tags (source columns from Task 4.8) ---
TITLE_TEXT_COLUMN = "title_text"
TAGS_TEXT_COLUMN = "tags_text"
CV_GROUP_COLUMN = "cv_group"
TITLE_TEXT_COLUMNS: tuple[str, ...] = (TITLE_TEXT_COLUMN, TAGS_TEXT_COLUMN, CV_GROUP_COLUMN)
# A word (or tag) keeps its feature only if it occurs in at least this many
# different cv_groups (accession lots) of the training fold. Words of fewer
# lots are mostly personal names ("meketre": 884 records, 3 lots) that act
# as lot identifiers. 5 is a starting value (Task 4.8 exploration: 3, 5 and
# 10 gave similar scores); it can be tuned in Phase 6.
MIN_GROUP_COUNT: int = 5
# Words of at least two letters; digits and single letters are dropped.
WORD_PATTERN = r"(?u)\b[a-z][a-z]+\b"
# ``cv_group`` is read only to choose the vocabulary during fit; it is never
# an output feature.

# --- Group L: leakage probe (Task 4.7; never in the main model) ---
# Gallery Number: galleries are arranged by period (median gallery 101 for
# Predynastic ... 134 for Ptolemaic) and a gallery -> most frequent period
# lookup is 88-93% accurate on displayed training objects under grouped CV.
# Is Timeline Work: a curatorial selection made after dating (V = 0.06).
GALLERY_COLUMN = "Gallery Number"
TIMELINE_COLUMN = "Is Timeline Work"
LEAKAGE_COLUMNS: tuple[str, ...] = (GALLERY_COLUMN, TIMELINE_COLUMN)


def split_multi_value(text: str) -> list[str]:
    """Split one multi-value string into its values.

    Example: ``"wood|mud|paint"`` -> ``["wood", "mud", "paint"]``;
    ``""`` -> ``[]``.
    """
    return [value for value in text.split(MULTI_VALUE_SEPARATOR) if value]


def fill_missing_text(values: Iterable) -> np.ndarray:
    """Replace missing values by ``""`` so text tools can read the column.

    Args:
        values: One column (Series or 1-D array); missing values may be NaN,
            None or ``pd.NA``.

    Returns:
        A 1-D object array of strings.
    """
    return pd.Series(values, dtype="object").fillna("").astype(str).to_numpy()


def multi_hot_encoder(min_count: int) -> Pipeline:
    """Multi-hot encoder for one ``|``-separated column.

    Every value seen in at least ``min_count`` records of the training fold
    gets one 0/1 column ("does the record contain this value?"). A record may
    have several 1s. Rarer and unseen values get no column.

    ``CountVectorizer`` is normally used for words in documents; here each
    record is a "document" and each value is a "word". ``binary=True`` gives
    0/1 instead of counts, and ``min_df`` is the minimum number of records.
    """
    return Pipeline([
        ("fill", FunctionTransformer(fill_missing_text, feature_names_out="one-to-one")),
        ("encode", CountVectorizer(tokenizer=split_multi_value, token_pattern=None,
                                   lowercase=False, binary=True, min_df=min_count)),
    ])


def one_hot_encoder(min_count: int) -> OneHotEncoder:
    """One-hot encoder that groups rare categories as "infrequent".

    Categories with fewer than ``min_count`` records in the training fold,
    and categories never seen during ``fit``, share one
    ``..._infrequent_sklearn`` column. (If no category is rare during
    ``fit``, that column does not exist and an unseen category gives all
    zeros in the block; with the real training folds it always exists.)
    """
    return OneHotEncoder(min_frequency=min_count, handle_unknown="infrequent_if_exist",
                         sparse_output=False)


def material_transformer(min_count: int = MIN_CATEGORY_COUNT) -> ColumnTransformer:
    """Group A (Task 4.1): unfitted transformer for the material features.

    Blocks (the prefix of each output feature name):

    * ``material__``: one-hot of ``primary_material``.
    * ``material_family__``: one-hot of ``primary_material_family``.
    * ``contains__``: multi-hot of ``materials`` (all materials named in
      Medium, including surface materials such as paint, ink, glaze and
      gilding; this replaces the ``has_*`` flags of Task 3.3).
    * ``n_materials__``: number of materials, passed through unscaled
      (scaling is model-specific and is done in Phase 5).

    Args:
        min_count: Minimum number of training-fold records for a category or
            material to get its own feature.

    Returns:
        An unfitted ``ColumnTransformer`` that reads :data:`MATERIAL_COLUMNS`
        and outputs a dense numeric array.
    """
    return ColumnTransformer(
        [
            ("material", one_hot_encoder(min_count), [PRIMARY_MATERIAL_COLUMN]),
            ("material_family", one_hot_encoder(min_count), [MATERIAL_FAMILY_COLUMN]),
            # A single column name (not a list) gives the encoder a 1-D column.
            ("contains", multi_hot_encoder(min_count), MATERIAL_LIST_COLUMN),
            ("n_materials", "passthrough", [MATERIAL_COUNT_COLUMN]),
        ],
        sparse_threshold=0.0,  # always return a dense array
    )


def object_type_transformer(min_count: int = MIN_CATEGORY_COUNT) -> ColumnTransformer:
    """Group B (Task 4.2): unfitted transformer for the object-type features.

    Blocks:

    * ``object_type__``: one-hot of ``object_type`` (1,455 values in
      training; types with fewer than ``min_count`` training-fold records,
      or unseen, share the "infrequent" column).
    * ``object_flags__``: ``object_is_fragment`` and ``object_is_model`` as 0/1.

    Args:
        min_count: Minimum number of training-fold records for a type to get
            its own feature.

    Returns:
        An unfitted ``ColumnTransformer`` that reads
        :data:`OBJECT_TYPE_COLUMNS` and outputs a dense numeric array.
    """
    return ColumnTransformer(
        [
            ("object_type", one_hot_encoder(min_count), [OBJECT_TYPE_COLUMN]),
            ("object_flags", "passthrough", list(OBJECT_FLAG_COLUMNS)),
        ],
        sparse_threshold=0.0,
    )


def log10_size(values) -> np.ndarray:
    """Base-10 logarithm of sizes in cm; missing or non-positive values -> NaN.

    Example: ``[1, 10, 1250, NaN]`` -> ``[0, 1, 3.097, NaN]``. Sizes in the
    training records run from 0.02 cm to 2,080 cm; on the log scale every
    tenfold step is the same distance.
    """
    sizes = np.asarray(values, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sizes > 0, np.log10(sizes), np.nan)


def _log10_names(transformer, input_features) -> list[str]:
    """Feature names for :func:`log10_size`: ``dim_max_cm`` -> ``log10_dim_max_cm``."""
    return [f"log10_{name}" for name in input_features]


def size_transformer() -> ColumnTransformer:
    """Group C (Task 4.3): unfitted transformer for the size features.

    Blocks:

    * ``size__log10_dim_max_cm``: log10 of the largest size; a missing size
      is replaced by the **median of the training fold** (learned in
      ``fit``, so it is never computed from test records).
    * ``size_missing__missingindicator_dim_max_cm``: 1 if the size was
      missing. Kept in group C on purpose: without it, imputed records all
      share the median value and a tree could detect them anyway. The column
      always exists, even if a fold has no missing size.

    Not scaled here: scaling is model-specific (Phase 5).

    Returns:
        An unfitted ``ColumnTransformer`` that reads :data:`SIZE_COLUMNS` and
        outputs a dense numeric array.
    """
    log_then_impute = Pipeline([
        ("log10", FunctionTransformer(log10_size, feature_names_out=_log10_names)),
        ("impute", SimpleImputer(strategy="median")),
    ])
    return ColumnTransformer(
        [
            ("size", log_then_impute, list(SIZE_COLUMNS)),
            ("size_missing", MissingIndicator(features="all"), list(SIZE_COLUMNS)),
        ],
        sparse_threshold=0.0,
    )


def fill_missing_category(table) -> pd.DataFrame:
    """Replace missing values in a table of categories by :data:`MISSING_CATEGORY`."""
    return pd.DataFrame(table).astype("object").fillna(MISSING_CATEGORY)


def derived_table(table, derive, name: str) -> pd.DataFrame:
    """Apply ``derive`` (a Series -> Series rule) to a one-column table.

    Example: ``derive=locale_kinds, name="locale_kind"`` turns a column of
    Locales into a column ``locale_kind`` of kinds of place.
    """
    table = pd.DataFrame(table)
    return pd.DataFrame({name: derive(table.iloc[:, 0])}, index=table.index)


def _derived_name(transformer, input_features) -> list[str]:
    """Feature name of :func:`derived_table`'s single output column."""
    return [transformer.kw_args["name"]]


def derived_column(derive, name: str) -> FunctionTransformer:
    """Transformer that applies a fixed rule ``derive`` and names the result ``name``."""
    return FunctionTransformer(derived_table, kw_args={"derive": derive, "name": name},
                               feature_names_out=_derived_name)


def flag_table(table) -> pd.DataFrame:
    """True -> 1.0, anything else (False, missing) -> 0.0, column by column."""
    return pd.DataFrame(table).eq(True).astype(float)


def is_present(values: pd.Series) -> pd.Series:
    """1.0 if the value is present and not blank, else 0.0."""
    return (values.notna() & values.astype(str).str.strip().ne("")).astype(float)


def provenance_uncertain(geography_types: pd.Series) -> pd.Series:
    """1.0 if Geography Type marks the find spot as uncertain ("Probably from" ...)."""
    return (geography_types.astype("object").fillna("").astype(str)
            .str.contains(PROVENANCE_UNCERTAIN_PATTERN, case=False, regex=True)
            .astype(float))


def dim_unlabeled_only(statuses: pd.Series) -> pd.Series:
    """1.0 if Dimensions gave numbers without labels such as "H." or "W."."""
    return statuses.eq(DIM_UNLABELED_STATUS).astype(float)


def gallery_labels(galleries: pd.Series) -> pd.Series:
    """Gallery numbers as text categories: ``122.0`` -> ``"122"``; missing stays missing.

    The number is read as a name, not a quantity: one-hot encoding treats
    gallery 122 and 123 as unrelated categories.
    """
    numbers = pd.to_numeric(galleries, errors="coerce").astype("Int64")
    return numbers.astype("string").astype("object").where(numbers.notna(), np.nan)


def category_encoder(min_count: int) -> Pipeline:
    """Missing -> "missing" category, then one-hot with rare grouping."""
    return Pipeline([
        ("fill", FunctionTransformer(fill_missing_category, feature_names_out="one-to-one")),
        ("encode", one_hot_encoder(min_count)),
    ])


def derived_category_encoder(derive, name: str, min_count: int) -> Pipeline:
    """Derive a category with a fixed rule, then encode it with :func:`category_encoder`.

    The rule (``derive``) learns nothing; only the encoder is fitted.
    """
    return Pipeline([
        ("derive", derived_column(derive, name)),
        ("encode", category_encoder(min_count)),
    ])


def find_context_transformer(min_count: int = MIN_CATEGORY_COUNT) -> ColumnTransformer:
    """Group D (Task 4.4): unfitted transformer for the find-context features.

    Blocks (each one-hot; values with fewer than ``min_count`` training-fold
    records share an "infrequent" column; a missing value is its own
    category ``missing``):

    * ``region__``: ``region_clean`` (e.g. "Upper Egypt, Thebes").
    * ``subregion__``: ``subregion_clean`` (e.g. "Lisht North").
    * ``locale_kind__``: the kind of place in ``locale_clean`` (palace,
      pyramid, temple, tomb, cemetery, settlement, quarry, other), never its
      name; placeholders count as missing.

    Returns:
        An unfitted ``ColumnTransformer`` that reads
        :data:`FIND_CONTEXT_COLUMNS` and outputs a dense numeric array.
    """
    return ColumnTransformer(
        [
            ("region", category_encoder(min_count), [REGION_COLUMN]),
            ("subregion", category_encoder(min_count), [SUBREGION_COLUMN]),
            ("locale_kind", derived_category_encoder(locale_kinds, "locale_kind", min_count),
             [LOCALE_COLUMN]),
        ],
        sparse_threshold=0.0,
    )


def acquisition_transformer(min_count: int = MIN_CATEGORY_COUNT) -> ColumnTransformer:
    """Group E (Task 4.5): unfitted transformer for the acquisition features.

    These features describe the history of the Met's collection, not of
    Egypt. Phase 6 compares models with and without them to measure how much
    the predictions depend on how the collection was gathered.

    Blocks:

    * ``acquisition_method__``: one-hot of the method read from Credit Line
      (gift, bequest, purchase, fund, museum_accession, other; missing is its
      own category). See acquisition.py.
    * ``excavator__``: one-hot of who excavated (Excavation without the
      season, e.g. "MMA", "Petrie/Carter"); ``missing`` means not excavated
      or not recorded; excavators with fewer than ``min_count``
      training-fold records share the "infrequent" column.
    * ``accession_year__AccessionYear``: the year the Met acquired the
      object, as a number; a missing year is replaced by the **median of the
      training fold**.
    * ``accession_year_missing__missingindicator_AccessionYear``: 1 if the
      year was missing (always present, as in group C).

    Returns:
        An unfitted ``ColumnTransformer`` that reads
        :data:`ACQUISITION_COLUMNS` and outputs a dense numeric array.
    """
    return ColumnTransformer(
        [
            ("acquisition_method",
             derived_category_encoder(acquisition_methods, "acquisition_method", min_count),
             [CREDIT_LINE_COLUMN]),
            ("excavator", derived_category_encoder(excavators, "excavator", min_count),
             [EXCAVATION_COLUMN]),
            ("accession_year", SimpleImputer(strategy="median"), [ACCESSION_YEAR_COLUMN]),
            ("accession_year_missing", MissingIndicator(features="all"),
             [ACCESSION_YEAR_COLUMN]),
        ],
        sparse_threshold=0.0,
    )


def documentation_transformer() -> ColumnTransformer:
    """Group F (Task 4.6): unfitted transformer for documentation features.

    These describe how the record was written, not the object: whether the
    curator was unsure, how fully the object was measured, whether the find
    spot is certain. All are fixed rules or passthrough; nothing is learned.

    Blocks (all numeric, never missing):

    * ``medium_flags__``: ``medium_is_uncertain`` ("(?)", "or" in Medium) and
      ``medium_mentions_modern`` (modern restoration named), as 0/1.
    * ``dim_count__dim_n_measurements``: number of measurements in
      Dimensions (0 when Dimensions is missing; overlaps with the size
      indicator of group C only for 0).
    * ``dim_flags__dim_has_repeated_label``: a measurement label repeats.
    * ``dim_unlabeled__dim_unlabeled_only``: numbers without labels.
    * ``provenance__provenance_uncertain``: Geography Type says "Probably",
      "Possibly", "Said to be", "Presumably", "Reportedly" or "Formerly".

    Returns:
        An unfitted ``ColumnTransformer`` that reads
        :data:`DOCUMENTATION_COLUMNS` and outputs a dense numeric array.
    """
    return ColumnTransformer(
        [
            ("medium_flags", FunctionTransformer(flag_table, feature_names_out="one-to-one"),
             list(MEDIUM_FLAG_COLUMNS)),
            ("dim_count", "passthrough", [DIM_COUNT_COLUMN]),
            ("dim_flags", FunctionTransformer(flag_table, feature_names_out="one-to-one"),
             list(DIM_FLAG_COLUMNS)),
            ("dim_unlabeled", derived_column(dim_unlabeled_only, "dim_unlabeled_only"),
             [DIM_STATUS_COLUMN]),
            ("provenance", derived_column(provenance_uncertain, "provenance_uncertain"),
             [GEOGRAPHY_TYPE_COLUMN]),
        ],
        sparse_threshold=0.0,
    )


def record_metadata_transformer() -> ColumnTransformer:
    """Group F2 (Task 4.6): record metadata, for a diagnostic experiment only.

    These flags come from processes that happened after the object was
    catalogued and dated (Wikidata projects, image rights, highlights,
    subject tagging). They are strongly associated with the period
    (``has_wikidata``: V = 0.34) for reasons that cannot be checked in the
    data, so they may carry the label indirectly. The student decided (Task
    4.6, Option A) to keep them out of the main model and to measure in
    Phase 6 how much they add.

    Blocks: ``record_flags__`` (``Is Public Domain``, ``Is Highlight``),
    ``has_wikidata__has_wikidata``, ``has_tags__has_tags`` (tags present;
    their content is not used here).
    """
    return ColumnTransformer(
        [
            ("record_flags", FunctionTransformer(flag_table, feature_names_out="one-to-one"),
             list(RECORD_FLAG_COLUMNS)),
            ("has_wikidata", derived_column(is_present, "has_wikidata"), [WIKIDATA_COLUMN]),
            ("has_tags", derived_column(is_present, "has_tags"), [TAGS_COLUMN]),
        ],
        sparse_threshold=0.0,
    )


class GroupSpreadVocabulary(BaseEstimator, TransformerMixin):
    """Bag of words that keeps only words found in several accession lots.

    Input: a two-column table, the text first and ``cv_group`` second.

    ``fit`` (training fold only):
        1. find the words of at least ``min_count`` records (like
           ``CountVectorizer(min_df=min_count)``);
        2. keep those that occur in at least ``min_groups`` different groups.
    ``transform``: one 0/1 column per kept word; ``cv_group`` is ignored, so
    held-out records need no group.

    Example: with ``min_groups=2``, "meketre" in 30 records of one lot gets
    no feature, while "scarab" in 30 records of 10 lots does.

    Args:
        min_count: Minimum number of training records per word.
        min_groups: Minimum number of different groups per word.
        multi_value: If True, the text is ``|``-separated values (Tags) and
            each whole value is one "word"; otherwise words are found with
            :data:`WORD_PATTERN`.
    """

    def __init__(self, min_count: int = MIN_CATEGORY_COUNT,
                 min_groups: int = MIN_GROUP_COUNT, multi_value: bool = False):
        self.min_count = min_count
        self.min_groups = min_groups
        self.multi_value = multi_value

    def _vectorizer(self, vocabulary=None) -> CountVectorizer:
        if self.multi_value:
            options = {"tokenizer": split_multi_value, "token_pattern": None}
        else:
            options = {"token_pattern": WORD_PATTERN}
        return CountVectorizer(lowercase=False, binary=True, vocabulary=vocabulary,
                               min_df=1 if vocabulary is not None else self.min_count,
                               **options)

    def fit(self, table, y=None):
        table = pd.DataFrame(table)
        texts = fill_missing_text(table.iloc[:, 0])
        groups = table.iloc[:, 1].to_numpy()
        try:
            counts = self._vectorizer().fit(texts)
        except ValueError:  # no word reaches min_count
            self.vocabulary_ = np.array([], dtype=object)
            return self
        matrix = counts.transform(texts).tocsc()
        words = counts.get_feature_names_out()
        n_groups = np.array([len(set(groups[matrix[:, j].indices]))
                             for j in range(len(words))])
        self.vocabulary_ = words[n_groups >= self.min_groups]
        return self

    def transform(self, table) -> np.ndarray:
        texts = fill_missing_text(pd.DataFrame(table).iloc[:, 0])
        if len(self.vocabulary_) == 0:
            return np.zeros((len(texts), 0))
        return self._vectorizer(list(self.vocabulary_)).transform(texts).toarray().astype(float)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.vocabulary_, dtype=object)


def title_text_transformer(min_count: int = MIN_CATEGORY_COUNT,
                           min_groups: int = MIN_GROUP_COUNT) -> ColumnTransformer:
    """Group G (Task 4.8): unfitted transformer for title words and tags.

    Source columns are ``title_text`` and ``tags_text`` (Title and Tags with
    royal names, the Aten and period words already removed; title_text.py).
    Inside each training fold, :class:`GroupSpreadVocabulary` keeps the
    words and tags of at least ``min_count`` records and ``min_groups``
    accession lots.

    Blocks: ``title__<word>`` (e.g. ``title__scarab``) and ``tags__<tag>``
    (e.g. ``tags__hieroglyphs``), 0/1 each.
    """
    return ColumnTransformer(
        [
            ("title", GroupSpreadVocabulary(min_count, min_groups),
             [TITLE_TEXT_COLUMN, CV_GROUP_COLUMN]),
            ("tags", GroupSpreadVocabulary(min_count, min_groups, multi_value=True),
             [TAGS_TEXT_COLUMN, CV_GROUP_COLUMN]),
        ],
        sparse_threshold=0.0,
    )


def leakage_probe_transformer(min_count: int = MIN_CATEGORY_COUNT) -> ColumnTransformer:
    """Group L (Task 4.7): leakage probe, for the Phase 6 leakage experiment only.

    Both columns are decided *after* the object is dated: curators place an
    object in the gallery of its period and choose Timeline works to
    represent periods. They therefore carry the label. The student decided
    (Task 4.7, Option A) never to use them in the main model, and to measure
    in Phase 6 how much they would inflate the scores.

    Blocks: ``gallery__`` (one-hot of the gallery number; no gallery ->
    ``missing``, i.e. not on display; rare galleries -> infrequent) and
    ``timeline__`` (``Is Timeline Work`` as 1.0 / 0.0).
    """
    return ColumnTransformer(
        [
            ("gallery", derived_category_encoder(gallery_labels, "gallery", min_count),
             [GALLERY_COLUMN]),
            ("timeline", FunctionTransformer(flag_table, feature_names_out="one-to-one"),
             [TIMELINE_COLUMN]),
        ],
        sparse_threshold=0.0,
    )


# --- Registries (Task 4.9) ----------------------------------------------------
# Name -> function returning an unfitted transformer. The name becomes the
# prefix of every output feature of the combined transformer.

# The main model's feature groups (A-G).
MAIN_FEATURE_GROUPS: dict[str, Callable[[], ColumnTransformer]] = {
    "A_material": material_transformer,
    "B_object_type": object_type_transformer,
    "C_size": size_transformer,
    "D_find_context": find_context_transformer,
    "E_acquisition": acquisition_transformer,
    "F_documentation": documentation_transformer,
    "G_title_text": title_text_transformer,
}

# Groups built only for diagnostic experiments in Phase 6, not for the main model.
DIAGNOSTIC_GROUPS: dict[str, Callable[[], ColumnTransformer]] = {
    "F2_record_metadata": record_metadata_transformer,
}

# Columns that reveal the period (Task 4.7): only for the Phase 6 experiment
# that measures how much leakage would inflate the scores.
LEAKAGE_PROBES: dict[str, Callable[[], ColumnTransformer]] = {
    "L_leakage_probe": leakage_probe_transformer,
}


def input_columns(transformer: ColumnTransformer) -> list[str]:
    """Every source column an unfitted ColumnTransformer reads, in first-use order.

    A block may name its column as a list (``["region_clean"]``) or as a
    single string (``"materials"``, for text tools that need a 1-D column);
    both are handled.
    """
    columns: list[str] = []
    for _, _, selected in transformer.transformers:
        for column in ([selected] if isinstance(selected, str) else selected):
            if column not in columns:
                columns.append(column)
    return columns


def main_feature_transformer(
        exclude: Sequence[str] = (),
        overrides: Mapping[str, Callable[[], ColumnTransformer]] | None = None,
) -> ColumnTransformer:
    """Task 4.9: unfitted transformer for all main-model groups (A-G).

    Each group reads only its own source columns. Output names have the form
    ``<group>__<block>__<value>``, e.g. ``A_material__material__primary_material_faience``.

    Args:
        exclude: Group names (keys of :data:`MAIN_FEATURE_GROUPS`) to leave
            out, for the Phase 6 ablation experiments, e.g.
            ``exclude=("G_title_text",)``.
        overrides: Group name -> factory, for the Phase 6 experiments only. A
            main group's name replaces that group; a new name adds a group
            after A-G, e.g. ``overrides=DIAGNOSTIC_GROUPS``.

    Raises:
        ValueError: If ``exclude`` names an unknown group, or leaves no group.
    """
    groups = {**MAIN_FEATURE_GROUPS, **(overrides or {})}
    unknown = set(exclude) - set(groups)
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
    blocks = []
    for group, make_transformer in groups.items():
        if group not in exclude:
            transformer = make_transformer()
            blocks.append((group, transformer, input_columns(transformer)))
    if not blocks:
        raise ValueError("No feature group left after exclusion")
    return ColumnTransformer(blocks, sparse_threshold=0.0)


def features_per_block(feature_names: Iterable[str]) -> pd.Series:
    """Count output features per block, using the ``block__`` name prefix.

    Example: ``["material__material_faience", "contains__paint"]`` ->
    ``material: 1, contains: 1``.
    """
    blocks = pd.Series([name.split("__", 1)[0] for name in feature_names])
    return blocks.value_counts(sort=False).rename("n_features")
