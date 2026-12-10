"""Phase 3, Task 3.5: detect modern facsimiles of ancient paintings.

A facsimile is a 20th-century copy (usually tempera on paper) of an ancient
tomb or temple painting. The Met labels it with the period of the *original*
wall, but its Medium and Dimensions describe the *modern copy*. Training on it
would teach the model a museum habit ("paper means New Kingdom") instead of
anything about ancient objects, so facsimiles are kept out of training
(student decision, Option A) but kept in the data for later analysis.

Detection is by what the object is, not by how its date was catalogued: a
record is a facsimile if

* its Object Name says "facsimile" or "restored copy", or
* its Medium is a painting technique on a modern support, e.g.
  "Tempera on paper", "Water color on paper", "Oil on canvas".

Ancient paintings ("Tempera on mud plaster", "Linen, tempera paint") do not
match the second rule because their support is not paper or canvas.
"""

import pandas as pd

FACSIMILE_ROLE = "facsimile"

_NAME_PATTERN = r"facsimile|restored copy"
_MEDIUM_PATTERN = r"(?:tempera|water ?colou?r|oil|ink)\s+on\s+(?:paper|canvas)"


def detect_facsimiles(object_name: pd.Series, medium: pd.Series) -> pd.Series:
    """Return a boolean Series: True where the record is a modern facsimile.

    Args:
        object_name: Object Name text (raw or cleaned; case is ignored).
        medium: Medium text (raw or cleaned; case is ignored).

    Example:
        >>> detect_facsimiles(pd.Series(["Facsimile, Nakht (TT 52)", "Wall painting"]),
        ...                   pd.Series(["Tempera on paper", "Tempera on mud plaster"])).tolist()
        [True, False]
    """
    by_name = object_name.astype("string").str.contains(_NAME_PATTERN, case=False, regex=True)
    by_medium = medium.astype("string").str.contains(_MEDIUM_PATTERN, case=False, regex=True)
    return (by_name.fillna(False) | by_medium.fillna(False)).astype(bool)


def modeling_role(record_role: pd.Series, is_facsimile: pd.Series) -> pd.Series:
    """Phase 2 ``record_role`` with every facsimile moved to :data:`FACSIMILE_ROLE`.

    The Phase 2 column is not changed; this returns a new Series.
    """
    return record_role.where(~is_facsimile, FACSIMILE_ROLE)
