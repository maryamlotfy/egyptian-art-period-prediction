"""Extract a clean object type from the Met ``Object Name`` (Phase 3, Task 3.2).

Object Name is free text such as ``"Amulet, Isis, standing"`` or
``"Relief fragments (47)"``. Its first segment (before a comma or semicolon)
names the kind of object; later segments describe it and often contain royal
names ("Scarab, Amenhotep III"), which would leak the period.

Extraction steps (:func:`extract_object_type`):

1. Take the first segment, lower-cased via ``text_key``.
2. Remove bracketed notes ("(47)", "(1 of 25)", "(?)").
3. "fragment(s)" → flag ``is_fragment`` and keep the base type
   ("relief fragment" → relief).
4. A leading "model" → flag ``is_model`` and keep the base type
   ("model boat" → boat).
5. Royal names (built from the data's Reign column) are removed and flagged
   ("head of akhenaten" → head).
6. Plurals are mapped to the singular when the singular also occurs
   ("beads" → bead).

Grouping rare types into "other" is NOT done here: choosing the most frequent
types must happen inside each training fold (Phase 4/5) to avoid leakage.
"""

import re

import pandas as pd

from text_cleaning import text_key

UNKNOWN_TYPE = "unknown"
FRAGMENT_TYPE = "fragment"  # a fragment whose object kind is not stated
MODEL_TYPE = "model"        # a model whose object kind is not stated

_FIRST_SEGMENT_RE = re.compile(r"[,;]")
_BRACKETS_RE = re.compile(r"\([^)]*\)?|\[[^\]]*\]?")  # also an unclosed "("
_FRAGMENT_RE = re.compile(r"\b(?:fragments?|frag\.)\b(?:\s+of\s+(?:an?|the)\b)?")
_MODEL_RE = re.compile(r"^model\b")
_TRAILING_JUNK_RE = re.compile(r"^[\s\-–?.:/]+|[\s\-–?.:/]+$")
# Connecting words left dangling after a removal ("statue of pharaoh or").
_DANGLING_WORD_RE = re.compile(r"(?:\s+\b(?:of|or|and|with|the|a|an|for)\b)+$")
_SPACES_RE = re.compile(r"\s+")

# --- Royal names ---------------------------------------------------------------

# Capitalised words in Reign values that are NOT names.
_REIGN_STOPWORDS = frozenset({
    "reign", "joint", "early", "earlier", "late", "later", "sole", "possibly",
    "probably", "perhaps", "or", "to", "and", "of", "from", "reused", "period",
    "pontificate", "coregency", "co-regency", "dynasty", "king", "queen",
    "first", "second", "third", "half", "middle", "end", "beginning", "year",
    "years", "after", "before", "until", "time", "reigns",
    # Titles and gods that occur in Reign values ("High Priest of Amun",
    # "Horus name") but are not royal names. Removing them from object types
    # would damage ordinary descriptions ("Isis nursing Horus", "priest",
    # "high-shouldered jar").
    "high", "priest", "horus", "amun",
})
_CAPITALISED_WORD_RE = re.compile(r"\b[A-Z][a-z]+(?:-[a-z]+)?\b")

# Royal names that occur in Object Name but never in the Reign column (queens,
# a throne name, and a name shorter than _MIN_NAME_LENGTH). Found by auditing
# capitalised words that survived into object types (Task 3.2).
SUPPLEMENTARY_ROYAL_NAMES: frozenset[str] = frozenset({
    "nefertiti", "sitamun", "nimaatre", "nubkaure", "aya",
})
# Names shorter than this are skipped: they are too likely to be ordinary
# words or fragments of words.
_MIN_NAME_LENGTH = 4


def royal_names_from_reign(reign: pd.Series) -> frozenset[str]:
    """Collect lower-case royal names from the Reign column.

    ``"Joint reign of Hatshepsut and Thutmose III"`` contributes
    ``hatshepsut`` and ``thutmose``. Regnal numbers (III) are dropped because
    they are upper-case only and are not matched by the word pattern.

    The Reign column is used *only* to build this blocklist, never as a
    feature.

    Args:
        reign: The ``Reign`` column.

    Returns:
        A frozen set of lower-case names.
    """
    names = set()
    for value in reign.dropna().astype(str):
        for word in _CAPITALISED_WORD_RE.findall(value):
            lowered = word.lower()
            if lowered not in _REIGN_STOPWORDS and len(lowered) >= _MIN_NAME_LENGTH:
                names.add(lowered)
    return frozenset(names)


def _royal_name_pattern(royal_names: frozenset[str]) -> re.Pattern | None:
    """Regex matching "of <name> <numeral>" or "<name> <numeral>"."""
    if not royal_names:
        return None
    alternatives = "|".join(sorted(map(re.escape, royal_names), key=len, reverse=True))
    return re.compile(
        rf"(?:\bof\s+)?\b(?:king\s+|queen\s+)?(?:{alternatives})\b(?:\s+[ivx]+\b)?"
    )


# --- Plurals -------------------------------------------------------------------


def build_singular_map(types: pd.Series) -> dict[str, str]:
    """Map plural types to their singular when the singular also occurs.

    A purely linguistic rule applied to the type vocabulary; it uses no
    labels. Only a final "s" is removed (``beads`` → ``bead``,
    ``relief fragments`` is handled earlier by the fragment rule).

    Args:
        types: Candidate object types (before plural handling).

    Returns:
        ``{plural: singular}`` for every plural whose singular is present.
    """
    vocabulary = set(types.dropna())
    return {
        word: word[:-1]
        for word in vocabulary
        if word.endswith("s") and not word.endswith("ss") and word[:-1] in vocabulary
    }


# --- Extraction ----------------------------------------------------------------


def _tidy(text: str) -> str:
    text = _SPACES_RE.sub(" ", text)
    text = _TRAILING_JUNK_RE.sub("", text).strip()
    return _DANGLING_WORD_RE.sub("", text).strip()


def candidate_object_type(
    object_name: object, royal_pattern: re.Pattern | None = None
) -> dict:
    """Steps 1–5 of the extraction for one Object Name (before plurals).

    Segments are tried in order; if the first segment is nothing but a royal
    name ("Ptolemy, menat, cartouche, pendant"), the next one is used.

    Returns:
        A dict with ``object_type`` (candidate), ``is_fragment``,
        ``is_model`` and ``had_royal_name``.
    """
    key = text_key(object_name)
    if key is pd.NA:
        return {"object_type": UNKNOWN_TYPE, "is_fragment": False,
                "is_model": False, "had_royal_name": False}

    is_fragment = is_model = had_royal_name = False
    segment = ""
    for raw_segment in _FIRST_SEGMENT_RE.split(key):
        segment = _BRACKETS_RE.sub(" ", raw_segment)

        if _FRAGMENT_RE.search(segment):
            is_fragment = True
            segment = _tidy(_FRAGMENT_RE.sub(" ", segment))
        if _MODEL_RE.search(segment):
            is_model = True
            segment = _tidy(_MODEL_RE.sub(" ", segment))
        if royal_pattern is not None and royal_pattern.search(segment):
            had_royal_name = True
            segment = royal_pattern.sub(" ", segment)
        segment = _tidy(segment)

        # Stop at the first segment that still names something, unless it was
        # emptied only because it was a royal name: then try the next one.
        if segment or not had_royal_name:
            break

    if not segment:
        segment = FRAGMENT_TYPE if is_fragment else MODEL_TYPE if is_model else UNKNOWN_TYPE
    return {"object_type": segment, "is_fragment": is_fragment,
            "is_model": is_model, "had_royal_name": had_royal_name}


def extract_object_types(object_name: pd.Series, reign: pd.Series) -> pd.DataFrame:
    """Extract object type and flags for a whole column.

    Args:
        object_name: The (cleaned) ``Object Name`` column.
        reign: The ``Reign`` column, used only to build the royal-name list.

    Returns:
        A DataFrame aligned with ``object_name`` with columns
        ``object_type``, ``object_is_fragment``, ``object_is_model`` and
        ``object_name_had_royal_name``.
    """
    pattern = _royal_name_pattern(royal_names_from_reign(reign) | SUPPLEMENTARY_ROYAL_NAMES)
    cache = {name: candidate_object_type(name, pattern) for name in object_name.unique()}
    rows = pd.DataFrame([cache[name] for name in object_name], index=object_name.index)
    singular = build_singular_map(rows["object_type"])
    return pd.DataFrame({
        "object_type": rows["object_type"].replace(singular).astype("string"),
        "object_is_fragment": rows["is_fragment"].astype(bool),
        "object_is_model": rows["is_model"].astype(bool),
        "object_name_had_royal_name": rows["had_royal_name"].astype(bool),
    }, index=object_name.index)
