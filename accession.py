"""Accession-lot helpers.

The Met's object numbers encode the acquisition: ``30.8.859`` is object 859
of the 8th accession of 1930. Objects acquired together (one excavation
season, one purchase, one bequest) share the first two parts, called here
the *accession lot* (``30.8``). Records in one lot are often similar, so
cross-validation folds must keep a lot together (grouped CV).
"""

import pandas as pd


def accession_lot(object_number: pd.Series) -> pd.Series:
    """Return the first two dot-separated parts of each object number.

    Provisional rule, taken from explore3.py. Known special cases are not yet
    handled: numbers starting "O.C." collapse into one lot "O.C" (179
    records) and "X." numbers (270 records) follow a different scheme. These
    are reviewed in Phase 3.

    Args:
        object_number: The ``Object Number`` column.

    Returns:
        The lot identifier for each record, e.g. "30.8.859" -> "30.8".

    Example:
        >>> accession_lot(pd.Series(["30.8.859", "X.144.21"])).tolist()
        ['30.8', 'X.144']
    """
    return object_number.astype(str).str.split(".").str[:2].str.join(".")
