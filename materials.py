"""Extract materials from the Met ``Medium`` field (Phase 3, Task 3.3).

Medium is free text such as ``"Wood, gesso, paint"`` or
``"Travertine (Egyptian alabaster)"``. Splitting on commas does not work well
(colours, qualifiers and brackets give ~1,400 distinct "parts"), so instead the
text is **searched for known materials** from a controlled vocabulary
(:data:`MATERIALS`). Each vocabulary entry gives:

* a canonical name ("copper alloy" for bronze / cupreous metal / copper alloy),
* a family (stone, metal, ...), for a coarser feature,
* a role: ``body`` (what the object is made of) or ``surface`` (a coating or
  decoration: paint, ink, gesso, glaze, gilding ...).

The *primary material* is the first ``body`` material named in Medium; the
Met usually lists the main material first. Surface materials are kept in the
material list and as flags, but never chosen as primary unless nothing else is
named.

Grouping rare materials is not done here (it must happen inside training
folds, see object_types.py).
"""

import re
from typing import NamedTuple

import pandas as pd

from text_cleaning import text_key

BODY = "body"
SURFACE = "surface"
UNKNOWN_MATERIAL = "unknown"
UNKNOWN_FAMILY = "unknown"


class Material(NamedTuple):
    """One vocabulary entry."""

    name: str
    family: str
    role: str
    pattern: str  # regex, matched against the lower-case Medium


# Order does not matter: overlapping matches are resolved by keeping the
# longest one ("glazed limestone" -> limestone + glaze, "gold leaf" before
# "gold").
MATERIALS: tuple[Material, ...] = (
    # --- vitreous (faience family) ---
    Material("faience", "faience", BODY, r"faience|\bcomposition\b"),
    Material("egyptian blue", "faience", BODY, r"egyptian blue|blue frit|\bfrit\b"),
    Material("paste", "faience", BODY, r"\b(?:glass )?paste\b"),
    # --- glass ---
    Material("glass", "glass", BODY, r"\bglass\b"),
    # --- ceramic and earth ---
    Material("pottery", "ceramic", BODY, r"pottery|ceramic|earthenware|terra ?cotta|\bmarl\b|\bnile [abc]\b|\bware\b"),
    Material("clay", "ceramic", BODY, r"\bclay\b"),
    Material("mud", "ceramic", BODY, r"\bmud\b|unbaked earth|mudbrick|\bbricks?\b|nile silt|\bsilt\b|\bsand\b"),
    # --- stone ---
    Material("limestone", "stone", BODY, r"limestone"),
    Material("travertine", "stone", BODY, r"travertine|alabaster|\bcalcite\b"),
    Material("sandstone", "stone", BODY, r"sandstone"),
    Material("granite", "stone", BODY, r"\bgranite\b|syenite|\bgneiss\b"),
    Material("granodiorite", "stone", BODY, r"granodr?iorite"),
    Material("diorite", "stone", BODY, r"(?<!grano)diorite|\bdolerite\b|gabbro"),
    Material("basalt", "stone", BODY, r"basalt"),
    Material("greywacke", "stone", BODY, r"gr[ae]ywacke|siltstone|mudstone|\bschist\b"),
    Material("quartzite", "stone", BODY, r"quartzite"),
    Material("quartz", "stone", BODY, r"\bquartz\b|\bcrystal\b"),
    Material("steatite", "stone", BODY, r"steatite|steatie|soapstone"),
    Material("serpentinite", "stone", BODY, r"serpentin"),
    Material("anhydrite", "stone", BODY, r"anhydrite|gypsum"),
    Material("slate", "stone", BODY, r"\bslate\b"),
    Material("porphyry", "stone", BODY, r"porphyr"),
    Material("marble", "stone", BODY, r"marble"),
    Material("breccia", "stone", BODY, r"breccia"),
    Material("obsidian", "stone", BODY, r"obsidian"),
    Material("flint", "stone", BODY, r"\bflint\b|\bchert\b"),
    Material("carnelian", "stone", BODY, r"carnelian|\bsard\b"),
    Material("amethyst", "stone", BODY, r"amethyst"),
    Material("lapis lazuli", "stone", BODY, r"\blap[iu][sz]\b"),
    Material("turquoise", "stone", BODY, r"turquoise"),
    Material("jasper", "stone", BODY, r"jasper"),
    Material("agate", "stone", BODY, r"agate|onyx|chalcedony"),
    Material("beryl", "stone", BODY, r"beryl|emerald"),
    Material("garnet", "stone", BODY, r"garnet"),
    Material("feldspar", "stone", BODY, r"fel(?:d)?spar|amazonite"),
    Material("hematite", "stone", BODY, r"ha?ematite|malachite|aragonite|\bochre\b"),
    Material("stone", "stone", BODY, r"\bstones?\b|gritstone|magnesite|chlorite|\btalc\b|rhyolite|galena|brucite|limonite|goethite|listwaenite|volcanic"),
    # --- metal ---
    Material("gold", "metal", BODY, r"\bgold\b"),
    Material("silver", "metal", BODY, r"\bsilver\b"),
    Material("electrum", "metal", BODY, r"electrum"),
    Material("copper alloy", "metal", BODY, r"bronze|copper(?: alloy)?|cupreous(?: metal| alloy)?|\bbrass\b"),
    Material("iron", "metal", BODY, r"\biron\b"),
    Material("lead", "metal", BODY, r"\blead\b"),
    Material("metal", "metal", BODY, r"\bmetal\b"),
    # --- plant ---
    Material("wood", "plant", BODY,
             r"\bwood\b|limewood|boxwood|ebony|cedar|sycomore|sycamore|acacia|tamarisk|\bficus\b"),
    Material("papyrus", "plant", BODY, r"papyrus"),
    Material("reed", "plant", BODY, r"\breed|\brush\b|\bgrass(?:es)?\b|\bstraw\b|palm|basketry|bamboo"),
    Material("plant fiber", "plant", BODY, r"\bfib(?:er|re)s?\b|plant|vegetable|\bseeds?\b|\bfruit|\bleaves\b|\bbread\b|cereal|\bgrain\b|\bwheat\b|\btuber\b|\bbark\b|\blily\b"),
    # --- textile ---
    Material("linen", "textile", BODY, r"\blinen\b|\bflax\b|\bcloth\b|textile"),
    Material("cord", "textile", BODY, r"\bstring\b|\bcord\b|\bthread\b|\brope\b"),
    Material("wool", "textile", BODY, r"\bwool"),
    # --- animal ---
    Material("ivory", "animal", BODY, r"ivory|hippopotamus tooth|tusk"),
    Material("bone", "animal", BODY, r"\bbones?\b|antler"),
    Material("shell", "animal", BODY, r"\bshells?\b|bivalve|nacre|mother.of.pearl|\bpearls?\b|eggshell"),
    Material("leather", "animal", BODY, r"leather|rawhide|\bhide\b|\bskin\b"),
    Material("hair", "animal", BODY, r"\bhair\b"),
    Material("animal remains", "animal", BODY, r"animal remains|human remains|mummified|\bhorn\b"),
    # --- composite / organic ---
    Material("cartonnage", "composite", BODY, r"cartonnage"),
    Material("plaster", "composite", BODY, r"plaster|stucco|mortar"),
    Material("resin", "composite", BODY, r"\bresin|bitumen|\bpitch\b|adhesive|\bglue\b|mummification material"),
    Material("wax", "composite", BODY, r"\bwax\b|beeswax"),
    Material("organic material", "composite", BODY, r"organic"),
    # --- modern media (facsimiles; see Task 3.5) ---
    Material("paper", "modern", BODY, r"\bpaper\b|\bcanvas\b|\bboard\b"),
    # --- surface treatments ---
    Material("paint", SURFACE, SURFACE, r"\bpaint|painted|pigment|tempera|watercolou?r|\bwash\b|whitewash|encaustic|\bslip\b|\bdye"),
    Material("ink", SURFACE, SURFACE, r"\binks?\b"),
    Material("gesso", SURFACE, SURFACE, r"gesso"),
    Material("glaze", SURFACE, SURFACE, r"\bglaze|\bglazed"),
    Material("gilding", SURFACE, SURFACE, r"gold leaf|gold foil|gilded|gilding|gilt"),
    Material("varnish", SURFACE, SURFACE, r"varnish"),
    Material("graphite", SURFACE, SURFACE, r"graphite|pencil|charcoal"),
)

MATERIAL_FAMILIES: tuple[str, ...] = tuple(dict.fromkeys(m.family for m in MATERIALS))

_COMBINED_RE = re.compile(
    "|".join(f"(?P<m{i}>{m.pattern})" for i, m in enumerate(MATERIALS))
)
_ALL_PATTERNS = [(i, re.compile(m.pattern)) for i, m in enumerate(MATERIALS)]
_UNCERTAIN_RE = re.compile(r"\?|possibly|probably|perhaps")
_OR_RE = re.compile(r"\bor\b")
_MODERN_RE = re.compile(r"modern|restor|\bfacsimile\b|\bcopy\b")


def find_materials(medium: object) -> list[Material]:
    """Return the vocabulary materials named in one Medium value, in text order.

    Every pattern is searched; when two matches overlap, the longer one wins
    ("gold leaf" -> gilding, not gold). Duplicates are kept once, at their
    first position.

    Args:
        medium: One Medium value (raw or cleaned).

    Returns:
        A list of :class:`Material` entries (empty if nothing is recognised).
    """
    key = text_key(medium)
    if key is pd.NA:
        return []
    matches = [
        (match.start(), match.end(), index)
        for index, pattern in _ALL_PATTERNS
        for match in pattern.finditer(key)
    ]
    # Longest first, then keep a match only if it does not overlap a kept one.
    matches.sort(key=lambda m: (-(m[1] - m[0]), m[0]))
    kept: list[tuple[int, int, int]] = []
    for start, end, index in matches:
        if all(end <= k_start or start >= k_end for k_start, k_end, _ in kept):
            kept.append((start, end, index))
    kept.sort()
    ordered = list(dict.fromkeys(index for _, _, index in kept))
    return [MATERIALS[index] for index in ordered]


def _is_uncertain(text: str) -> bool:
    """True if Medium expresses doubt about the material.

    "?" / possibly / probably always count. "A or B" counts only when A and B
    are *different* vocabulary materials: "Bronze or copper alloy" is the
    Met's standard wording for one material (copper alloy), whereas
    "Steatite or serpentinite" is a real doubt.
    """
    if _UNCERTAIN_RE.search(text):
        return True
    sides = _OR_RE.split(text)
    if len(sides) < 2:
        return False
    names = [
        {m.name for m in find_materials(side)} for side in sides
    ]
    left, right = names[0], names[1]
    return bool(left and right and not (left & right))


def describe_medium(medium: object) -> dict:
    """Summarise one Medium value as feature-ready fields.

    Returns:
        A dict with ``materials`` (``|``-joined canonical names),
        ``n_materials``, ``primary_material``, ``primary_material_family``,
        ``has_paint``, ``has_ink``, ``has_gilding``, ``has_glaze``,
        ``medium_is_uncertain`` and ``medium_mentions_modern``.
    """
    found = find_materials(medium)
    names = [m.name for m in found]
    body = [m for m in found if m.role == BODY]
    primary = body[0] if body else (found[0] if found else None)
    key = text_key(medium)
    text = "" if key is pd.NA else key
    return {
        "materials": "|".join(names) if names else pd.NA,
        "n_materials": len(names),
        "primary_material": primary.name if primary else UNKNOWN_MATERIAL,
        "primary_material_family": primary.family if primary else UNKNOWN_FAMILY,
        "has_paint": "paint" in names,
        "has_ink": "ink" in names,
        "has_gilding": "gilding" in names,
        "has_glaze": "glaze" in names,
        "medium_is_uncertain": _is_uncertain(text),
        "medium_mentions_modern": bool(_MODERN_RE.search(text)),
    }


def extract_materials(medium: pd.Series) -> pd.DataFrame:
    """Apply :func:`describe_medium` to a whole column (cached per distinct value).

    Returns:
        A DataFrame aligned with ``medium``; see :func:`describe_medium` for
        the columns.
    """
    cache = {value: describe_medium(value) for value in medium.unique()}
    result = pd.DataFrame([cache[value] for value in medium], index=medium.index)
    result["materials"] = result["materials"].astype("string")
    return result


def unmatched_parts(medium: pd.Series) -> pd.Series:
    """Comma-separated parts of Medium that contain no vocabulary material.

    A coverage check for the vocabulary: returns part → number of records,
    most frequent first.
    """
    counts: dict[str, int] = {}
    for value, n in medium.dropna().value_counts().items():
        key = text_key(value)
        if key is pd.NA:
            continue
        for part in re.split(r"[,;]", key):
            part = part.strip(" .()")
            if part and not find_materials(part):
                counts[part] = counts.get(part, 0) + int(n)
    return pd.Series(counts, dtype=int).sort_values(ascending=False)
