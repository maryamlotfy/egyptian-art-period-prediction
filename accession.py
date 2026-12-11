"""Accession-lot helpers.

The Met's object numbers encode the acquisition: ``30.8.859`` is object 859
of the 8th accession of 1930. Objects acquired together (one excavation
season, one purchase, one bequest) share the first two parts, called here
the *accession lot* (``30.8``). Records in one lot are often similar, so
cross-validation folds must keep a lot together (grouped CV).

Two functions:

* :func:`accession_lot` (Phase 2): the first two dot-separated parts. Kept
  unchanged so the Phase 2 dataset stays reproducible.
* :func:`cv_group` (Phase 3, Task 3.8): the group used for cross-validation.
  It corrects one problem of :func:`accession_lot`: for a two-part number
  with a part suffix ("11.165a", "47.123a–g"), the suffix became part of the
  lot, so the parts of one object fell into different groups. Special cases,
  reviewed in Task 3.8 and kept as they are: all "O.C." numbers form one
  group (relationships unknown, so they are kept together), "X." numbers
  group by their second part ("X.613"), "INST." numbers are facsimiles.
"""

import pandas as pd

# "<year or X>.<number><suffix>": keep "<year or X>.<number>", drop the suffix
# (letters, ", b", "–g", ...). Other lots, e.g. "O.C", are returned unchanged.
_LOT_WITH_SUFFIX = r"^((?:\d+|X)\.\d+)\D.*$"


def accession_lot(object_number: pd.Series) -> pd.Series:
    """Return the first two dot-separated parts of each object number.

    Phase 2 rule, taken from explore3.py. Its special cases are handled by
    :func:`cv_group`.

    Args:
        object_number: The ``Object Number`` column.

    Returns:
        The lot identifier for each record, e.g. "30.8.859" -> "30.8".

    Example:
        >>> accession_lot(pd.Series(["30.8.859", "X.144.21"])).tolist()
        ['30.8', 'X.144']
    """
    return object_number.astype(str).str.split(".").str[:2].str.join(".")


def cv_group(lot: pd.Series) -> pd.Series:
    """Cross-validation group: the accession lot without a part suffix.

    Only merges lots (parts of one object), never splits one.

    Args:
        lot: Output of :func:`accession_lot`.

    Example:
        >>> cv_group(pd.Series(["11.165a", "11.165b", "47.123a–g", "30.8", "O.C"])).tolist()
        ['11.165', '11.165', '47.123', '30.8', 'O.C']
    """
    return lot.astype(str).str.replace(_LOT_WITH_SUFFIX, r"\1", regex=True)
