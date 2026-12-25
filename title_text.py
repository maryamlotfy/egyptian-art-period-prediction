"""Remove royal and period names from Title and Tags (Phase 4, Task 4.8).

Title and Tags are free text that may name the king ("Scarab inscribed with
the name of Amenhotep III"), a period ("Coin from a Ptolemaic hoard") or a
period tag ("MK-Kings"). Such words reveal the target, so they are removed
by a fixed blocklist **before** any feature is learned:

* royal names collected from the Reign column (as in Task 3.2), the
  supplementary names of Task 3.2, and the names found by the Task 4.8
  audit (:data:`TITLE_EXTRA_ROYAL_NAMES`);
* names that point to one reign although they are not kings
  (:data:`PERIOD_ASSOCIATED_NAMES`, project decision);
* period words (:data:`PERIOD_WORDS`);
* period tags (:data:`BLOCKED_TAGS`).

The Reign column is used only to build the blocklist, never as a feature.
Other personal names (tomb owners such as "Meketre") are not removed here:
the lot-spread filter of group G (features.py) handles them inside each
training fold.
"""

import re

import pandas as pd

from object_types import SUPPLEMENTARY_ROYAL_NAMES, royal_names_from_reign

# Royal names that occur in Title but not in Reign or in the Task 3.2 list.
# Found by auditing the words after "throne name of", "cartouche of",
# "name of", "inscribed for" (Task 4.8): throne names, queens, a princess
# and an Early Dynastic king.
TITLE_EXTRA_ROYAL_NAMES: frozenset[str] = frozenset({
    "maatkare", "usermaatre", "menkheperenre",   # throne names
    "nefertari", "tiye", "neferure",             # queens and a princess
    "khasekhemwy",                               # king, Early Dynastic
})

# Not royal names, but tied to a single reign (project decision, Task 4.8):
# the Aten is the god of Akhenaten's reign; 135 training titles, all New
# Kingdom.
PERIOD_ASSOCIATED_NAMES: frozenset[str] = frozenset({"aten"})

# Words that name a period, a dynasty or a historical culture. Whole phrases
# come first in the regex (longest match), so "new kingdom" leaves no "new".
PERIOD_WORDS: tuple[str, ...] = (
    "old kingdom", "middle kingdom", "new kingdom", "intermediate period",
    "first intermediate", "second intermediate", "third intermediate",
    "early dynastic", "late period", "predynastic", "naqada", "badarian", "dynastic", "kingdom",
    "intermediate", "ptolemaic", "roman", "coptic", "byzantine", "hellenistic",
    "amarna", "ramesside", "saite", "kushite", "meroitic", "hyksos", "dynasty",
    "prehistoric", "neolithic", "paleolithic", "macedonian",
)

# Tags that name a period ("MK-Kings": 8 training records, all Middle Kingdom).
BLOCKED_TAGS: frozenset[str] = frozenset({"mk-kings"})

TAG_SEPARATOR = "|"
_SPACES_RE = re.compile(r"\s+")


def blocked_names(reign: pd.Series) -> frozenset[str]:
    """Every royal or reign-specific name that must not reach a feature."""
    return (royal_names_from_reign(reign) | SUPPLEMENTARY_ROYAL_NAMES
            | TITLE_EXTRA_ROYAL_NAMES | PERIOD_ASSOCIATED_NAMES)


def blocklist_pattern(names: frozenset[str]) -> re.Pattern:
    """Regex for a blocked name (with an optional regnal number) or a period word.

    Matches lower-case text: ``"ramesses ii"``, ``"tutankhamun"``,
    ``"ptolemaic"``. Longer names are tried first.
    """
    alternatives = sorted({*names, *PERIOD_WORDS}, key=len, reverse=True)
    joined = "|".join(map(re.escape, alternatives))
    return re.compile(rf"\b(?:{joined})\b(?:\s+[ivx]+\b)?")


def remove_blocked(text: object, pattern: re.Pattern) -> object:
    """Lower-case ``text`` and delete every blocklist match.

    ``"Scarab of Thutmose III"`` -> ``"scarab of"``. Missing stays missing;
    a text left empty becomes missing.
    """
    if pd.isna(text):
        return pd.NA
    cleaned = _SPACES_RE.sub(" ", pattern.sub(" ", str(text).lower())).strip()
    return cleaned or pd.NA


def remove_blocked_tags(tags: object, pattern: re.Pattern) -> object:
    """Lower-case the tags and drop every tag that is or contains a blocked word.

    ``"Scarabs|Tutankhamun|MK-Kings"`` -> ``"scarabs"``. Missing stays
    missing; no tag left -> missing.
    """
    if pd.isna(tags):
        return pd.NA
    kept = [tag for tag in (t.strip().lower() for t in str(tags).split(TAG_SEPARATOR))
            if tag and tag not in BLOCKED_TAGS and not pattern.search(tag)]
    return TAG_SEPARATOR.join(kept) or pd.NA


def clean_title_and_tags(titles: pd.Series, tags: pd.Series,
                         reign: pd.Series) -> pd.DataFrame:
    """Columns ``title_text`` and ``tags_text`` with blocked names removed.

    Args:
        titles: Normalized Title (``title_clean``).
        tags: Normalized Tags (``tags_clean``).
        reign: The Reign column, used only to build the blocklist.

    Returns:
        A table with the same index and the two cleaned columns.
    """
    pattern = blocklist_pattern(blocked_names(reign))
    return pd.DataFrame({
        "title_text": titles.map(lambda text: remove_blocked(text, pattern)).astype("string"),
        "tags_text": tags.map(lambda text: remove_blocked_tags(text, pattern)).astype("string"),
    }, index=titles.index)
