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
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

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


def features_per_block(feature_names: Iterable[str]) -> pd.Series:
    """Count output features per block, using the ``block__`` name prefix.

    Example: ``["material__material_faience", "contains__paint"]`` ->
    ``material: 1, contains: 1``.
    """
    blocks = pd.Series([name.split("__", 1)[0] for name in feature_names])
    return blocks.value_counts(sort=False).rename("n_features")
