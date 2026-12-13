"""Phase 3: build the cleaned dataset, one task at a time.

Input:  ``processed/egyptian_labeled.csv`` (Phase 2 output; never changed)
Output: ``processed/egyptian_clean.csv`` = every input column unchanged, plus
        new cleaned columns added by the Phase 3 tasks:

        * Task 3.1: ``<column>_clean`` for each column in :data:`TEXT_COLUMNS`.
        * Task 3.2: ``object_type``, ``object_is_fragment``,
          ``object_is_model``, ``object_name_had_royal_name``.
        * Task 3.3: material columns (see :data:`MATERIAL_COLUMNS`).
        * Task 3.4: size columns from Dimensions (see :data:`DIMENSION_COLUMNS`).
        * Task 3.5: ``is_facsimile`` and ``modeling_role`` (``record_role``
          with facsimiles moved to the role ``facsimile``). From Phase 4 on,
          training records are ``modeling_role == "train"``.
        * Task 3.6: ``date_doubt_reason``; training records whose Object Date
          contradicts their class get ``modeling_role`` ``label_doubt``.
        * Task 3.8: ``cv_group``, the cross-validation group (accession lot
          with part suffixes removed; see accession.py).
        * Task 4.8: ``title_text`` and ``tags_text``, Title and Tags with
          royal names, reign-specific names and period words removed (see
          title_text.py).

        ``outputs/text_normalization_summary.csv``: what Task 3.1 changed.
        ``outputs/object_types.csv``: every object type with record counts.
        ``outputs/materials.csv``: every material with record counts.
        ``outputs/material_unmatched_parts.csv``: Medium parts not recognised.
        ``outputs/dimension_parse_summary.csv``: parse status and value ranges.
        ``outputs/facsimiles.csv``: every detected facsimile, for review.
        ``outputs/label_doubts.csv``: training labels contradicted by their date.
        ``outputs/cv_group_merges.csv``: lots merged into one cv_group.

The script stops without writing if validation fails.

Run from the project root:
    .venv/bin/python build_clean_dataset.py
"""

import logging
import sys

import pandas as pd

from accession import cv_group
from build_labeled_dataset import validate_labeled_dataset
from config import OUTPUT_DIR, PROCESSED_DIR
from dates import DOUBT_REASONS, LABEL_DOUBT_ROLE, date_doubts
from dimensions import LINEAR_DIMENSIONS, PARSE_STATUSES, extract_dimensions
from facsimiles import FACSIMILE_ROLE, detect_facsimiles, modeling_role
from materials import MATERIALS, extract_materials, unmatched_parts
from object_types import extract_object_types
from period_mapping import RECORD_ROLES
from text_cleaning import normalize_column, text_change_summary
from title_text import blocked_names, blocklist_pattern, clean_title_and_tags

LABELED_PATH = PROCESSED_DIR / "egyptian_labeled.csv"
CLEAN_PATH = PROCESSED_DIR / "egyptian_clean.csv"
TEXT_SUMMARY_PATH = OUTPUT_DIR / "text_normalization_summary.csv"
OBJECT_TYPES_PATH = OUTPUT_DIR / "object_types.csv"
MATERIALS_PATH = OUTPUT_DIR / "materials.csv"
UNMATCHED_MATERIALS_PATH = OUTPUT_DIR / "material_unmatched_parts.csv"
DIMENSION_SUMMARY_PATH = OUTPUT_DIR / "dimension_parse_summary.csv"
FACSIMILES_PATH = OUTPUT_DIR / "facsimiles.csv"
LABEL_DOUBTS_PATH = OUTPUT_DIR / "label_doubts.csv"
CV_GROUP_MERGES_PATH = OUTPUT_DIR / "cv_group_merges.csv"

OBJECT_TYPE_COLUMNS: tuple[str, ...] = (
    "object_type",
    "object_is_fragment",
    "object_is_model",
    "object_name_had_royal_name",
)

# Free-text columns that later features may be built from (Phase 4 groups:
# object type, material, size, find context, acquisition, title text).
# Period, Dynasty, Reign and date columns are deliberately not cleaned here:
# they encode the target and are never features.
TEXT_COLUMNS: tuple[str, ...] = (
    "Object Name",
    "Title",
    "Medium",
    "Dimensions",
    "Credit Line",
    "Geography Type",
    "Country",
    "Region",
    "Subregion",
    "Locale",
    "Locus",
    "Excavation",
    "Tags",
)

logger = logging.getLogger(__name__)


def clean_column_name(column: str) -> str:
    """Name of the cleaned copy of a column: "Object Name" -> "object_name_clean"."""
    return column.lower().replace(" ", "_") + "_clean"


def add_normalized_text(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.1: add a normalized copy of every text column.

    Args:
        data: The labelled dataset.

    Returns:
        ``(result, summary)``: a copy of ``data`` with one ``*_clean`` column
        per :data:`TEXT_COLUMNS` entry, and a table describing the changes per
        column (see ``text_change_summary``).
    """
    result = data.copy()
    rows = {}
    for column in TEXT_COLUMNS:
        cleaned = normalize_column(data[column])
        result[clean_column_name(column)] = cleaned
        rows[column] = text_change_summary(data[column], cleaned)
    summary = pd.DataFrame.from_dict(rows, orient="index")
    summary.index.name = "column"
    return result, summary


def add_object_types(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.2: add the object type and its flags (see object_types.py).

    Args:
        data: The dataset after Task 3.1 (needs ``object_name_clean``).

    Returns:
        ``(result, summary)``: a copy with :data:`OBJECT_TYPE_COLUMNS` added,
        and one row per object type with total and training record counts and
        up to three example Object Names.
    """
    result = data.copy()
    types = extract_object_types(data["object_name_clean"], data["Reign"])
    for column in OBJECT_TYPE_COLUMNS:
        result[column] = types[column]

    is_train = result["record_role"] == "train"
    summary = result.groupby("object_type").agg(
        n_records=("object_type", "size"),
        n_train=("record_role", lambda roles: int((roles == "train").sum())),
        pct_fragment=("object_is_fragment", lambda s: round(100 * s.mean(), 1)),
        examples=("object_name_clean",
                  lambda s: " | ".join(s.dropna().drop_duplicates().head(3))),
    ).sort_values("n_records", ascending=False)
    summary["cum_pct_train"] = (
        100 * summary["n_train"].cumsum() / int(is_train.sum())
    ).round(1)
    return result, summary


MATERIAL_COLUMNS: tuple[str, ...] = (
    "materials",
    "n_materials",
    "primary_material",
    "primary_material_family",
    "has_paint",
    "has_ink",
    "has_gilding",
    "has_glaze",
    "medium_is_uncertain",
    "medium_mentions_modern",
)


def add_materials(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.3: add material columns extracted from ``medium_clean``.

    Args:
        data: The dataset after Task 3.1 (needs ``medium_clean`` and
            ``record_role``).

    Returns:
        ``(result, summary)``: a copy with :data:`MATERIAL_COLUMNS` added,
        and one row per vocabulary material with its family, role, the number
        of records naming it, the number where it is primary, and the
        training-record count.
    """
    result = data.copy()
    extracted = extract_materials(data["medium_clean"])
    for column in MATERIAL_COLUMNS:
        result[column] = extracted[column]

    is_train = result["record_role"] == "train"
    material_lists = result["materials"].fillna("").str.split("|")
    rows = []
    for material in MATERIALS:
        named = material_lists.map(lambda names, m=material.name: m in names)
        primary = result["primary_material"] == material.name
        rows.append({
            "material": material.name,
            "family": material.family,
            "role": material.role,
            "n_records_named": int(named.sum()),
            "n_records_primary": int(primary.sum()),
            "n_train_primary": int((primary & is_train).sum()),
        })
    summary = (pd.DataFrame(rows).set_index("material")
               .sort_values("n_records_named", ascending=False))
    return result, summary


DIMENSION_COLUMNS: tuple[str, ...] = (
    *(f"dim_{dimension}_cm" for dimension in LINEAR_DIMENSIONS),
    "weight_g",
    "dim_max_cm",
    "dim_n_measurements",
    "dim_has_repeated_label",
    "dim_unit_assumed",
    "dim_parse_status",
)


def add_dimensions(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.4: add numeric size columns parsed from ``dimensions_clean``.

    Args:
        data: The dataset after Task 3.1 (needs ``dimensions_clean``).

    Returns:
        ``(result, summary)``: a copy with :data:`DIMENSION_COLUMNS` added,
        and a summary with one row per numeric column (count, min, median,
        max) followed by one row per parse status (count).
    """
    result = data.copy()
    parsed = extract_dimensions(data["dimensions_clean"])
    for column in DIMENSION_COLUMNS:
        result[column] = parsed[column]

    numeric = [c for c in DIMENSION_COLUMNS if c.endswith("_cm") or c == "weight_g"]
    value_rows = result[numeric].agg(["count", "min", "median", "max"]).T
    status_rows = (result["dim_parse_status"].value_counts()
                   .reindex(PARSE_STATUSES, fill_value=0)
                   .rename("count").to_frame())
    status_rows.index = [f"status: {status}" for status in status_rows.index]
    summary = pd.concat([value_rows, status_rows]).round(3)
    summary.index.name = "item"
    return result, summary


FACSIMILE_COLUMNS: tuple[str, ...] = ("is_facsimile", "modeling_role")
MODELING_ROLES: tuple[str, ...] = (*RECORD_ROLES, FACSIMILE_ROLE, LABEL_DOUBT_ROLE)
FACSIMILE_REVIEW_COLUMNS: tuple[str, ...] = (
    "Object Number", "Object Name", "Medium", "Period", "Artist Display Name",
    "accession_lot", "record_role", "class_label",
)


def add_facsimiles(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.5: flag facsimiles and give them their own modelling role.

    Args:
        data: The dataset after Task 3.1 (needs ``object_name_clean``,
            ``medium_clean`` and ``record_role``).

    Returns:
        ``(result, facsimiles)``: a copy with :data:`FACSIMILE_COLUMNS` added,
        and the facsimile records (:data:`FACSIMILE_REVIEW_COLUMNS` that are
        present) for manual review. ``class_label`` is kept unchanged, so the
        period of the original painting stays available for Phase 7.
    """
    result = data.copy()
    result["is_facsimile"] = detect_facsimiles(data["object_name_clean"], data["medium_clean"])
    result["modeling_role"] = modeling_role(data["record_role"], result["is_facsimile"])
    columns = [c for c in FACSIMILE_REVIEW_COLUMNS if c in result.columns]
    return result, result.loc[result["is_facsimile"], columns]


LABEL_DOUBT_REVIEW_COLUMNS: tuple[str, ...] = (
    "Object Number", "Object Name", "Period", "Dynasty", "Object Date",
    "class_label", "date_doubt_reason",
)


def add_date_checks(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.6: move training records whose date contradicts the label.

    Only records with ``modeling_role == "train"`` are judged (the others
    have no class). Must run after :func:`add_facsimiles`.

    Args:
        data: Needs ``Object Date``, ``class_label`` and ``modeling_role``.

    Returns:
        ``(result, doubts)``: a copy with ``date_doubt_reason`` added (one of
        ``dates.DOUBT_REASONS``, missing otherwise) and those records'
        ``modeling_role`` set to ``label_doubt``; and the flagged records
        for manual review. ``class_label`` is kept unchanged.
    """
    result = data.copy()
    is_train = result["modeling_role"] == "train"
    reasons = pd.Series(pd.NA, index=result.index, dtype="string")
    reasons[is_train] = date_doubts(result.loc[is_train, "Object Date"],
                                    result.loc[is_train, "class_label"])
    result["date_doubt_reason"] = reasons
    result.loc[reasons.notna(), "modeling_role"] = LABEL_DOUBT_ROLE
    columns = [c for c in LABEL_DOUBT_REVIEW_COLUMNS if c in result.columns]
    return result, result.loc[reasons.notna(), columns]


def add_cv_groups(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3.8: add ``cv_group``, the group for grouped cross-validation.

    Args:
        data: Needs ``accession_lot`` and ``modeling_role``.

    Returns:
        ``(result, merges)``: a copy with ``cv_group`` added, and one row per
        cv_group formed from more than one accession lot (the merged lots,
        number of records and of training records).
    """
    result = data.copy()
    result["cv_group"] = cv_group(result["accession_lot"])
    lots_per_group = result.groupby("cv_group")["accession_lot"].nunique()
    merged = result[result["cv_group"].isin(lots_per_group[lots_per_group > 1].index)]
    merges = merged.groupby("cv_group").agg(
        accession_lots=("accession_lot", lambda s: " | ".join(sorted(s.astype(str).unique()))),
        n_records=("accession_lot", "size"),
        n_train=("modeling_role", lambda s: int((s == "train").sum())),
    )
    return result, merges


TITLE_TEXT_COLUMNS: tuple[str, ...] = ("title_text", "tags_text")


def add_title_text(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 4.8: add Title and Tags with royal and period names removed.

    Args:
        data: Needs ``title_clean``, ``tags_clean`` and ``Reign`` (used only
            to build the blocklist).

    Returns:
        ``(result, summary)``: a copy with :data:`TITLE_TEXT_COLUMNS` added,
        and per column the number of values present before and after, and
        the number of values the blocklist changed.
    """
    result = data.copy()
    cleaned = clean_title_and_tags(data["title_clean"], data["tags_clean"], data["Reign"])
    pattern = blocklist_pattern(blocked_names(data["Reign"]))
    rows = {}
    for column, source in zip(TITLE_TEXT_COLUMNS, ("title_clean", "tags_clean")):
        result[column] = cleaned[column]
        original = data[source].astype("string").str.lower()
        if column == "tags_text":
            blocked = original.str.contains(pattern) | original.str.contains("mk-kings",
                                                                             regex=False)
        else:
            blocked = original.str.contains(pattern)
        rows[column] = {
            "n_present_before": int(data[source].notna().sum()),
            "n_present_after": int(cleaned[column].notna().sum()),
            "n_with_blocked_word": int(blocked.fillna(False).sum()),
            "n_train_with_blocked_word": int((blocked.fillna(False)
                                              & (data["modeling_role"] == "train")).sum()),
        }
    summary = pd.DataFrame.from_dict(rows, orient="index")
    summary.index.name = "column"
    return result, summary


def validate_clean_dataset(clean: pd.DataFrame, labeled: pd.DataFrame) -> list[str]:
    """Check the cleaned dataset; return a list of problems (empty = valid).

    * Every labelled-dataset column is unchanged, and the label rules still
      hold (reuses ``validate_labeled_dataset``).
    * Every expected ``*_clean`` column exists.
    * Cleaning never creates a value where the original was missing.
    """
    problems = validate_labeled_dataset(clean[labeled.columns], labeled)
    for column in TEXT_COLUMNS:
        name = clean_column_name(column)
        if name not in clean.columns:
            problems.append(f"missing cleaned column: {name}")
            continue
        invented = clean[name].notna() & labeled[column].isna()
        if invented.any():
            problems.append(f"{name}: {int(invented.sum())} values where original was missing")

    for column in OBJECT_TYPE_COLUMNS:
        if column not in clean.columns:
            problems.append(f"missing column: {column}")
    if "object_type" in clean.columns and clean["object_type"].isna().any():
        problems.append("object_type has missing values (expected 'unknown' instead)")

    for column in MATERIAL_COLUMNS:
        if column not in clean.columns:
            problems.append(f"missing column: {column}")
    for column in DIMENSION_COLUMNS:
        if column not in clean.columns:
            problems.append(f"missing column: {column}")
    if "dim_max_cm" in clean.columns:
        sizes = clean[[c for c in DIMENSION_COLUMNS if c.endswith("_cm")]]
        if (sizes <= 0).any().any():
            problems.append("a size is zero or negative")
        no_text_but_size = labeled["Dimensions"].isna() & clean["dim_max_cm"].notna()
        if no_text_but_size.any():
            problems.append(f"{int(no_text_but_size.sum())} sizes without Dimensions text")
    for column in FACSIMILE_COLUMNS:
        if column not in clean.columns:
            problems.append(f"missing column: {column}")
    if "modeling_role" in clean.columns:
        unknown = set(clean["modeling_role"]) - set(MODELING_ROLES)
        if unknown:
            problems.append(f"unknown modeling roles: {sorted(unknown)}")
        is_fac_role = clean["modeling_role"] == FACSIMILE_ROLE
        if not is_fac_role.equals(clean["is_facsimile"].astype(bool)):
            problems.append("modeling_role 'facsimile' does not match is_facsimile")
        is_doubt = clean["modeling_role"] == LABEL_DOUBT_ROLE
        if "date_doubt_reason" in clean.columns:
            if not is_doubt.equals(clean["date_doubt_reason"].notna()):
                problems.append("modeling_role 'label_doubt' does not match date_doubt_reason")
            unknown_reasons = set(clean["date_doubt_reason"].dropna()) - set(DOUBT_REASONS)
            if unknown_reasons:
                problems.append(f"unknown date doubt reasons: {sorted(unknown_reasons)}")
        else:
            problems.append("missing column: date_doubt_reason")
        if (is_doubt & (labeled["record_role"] != "train")).any():
            problems.append("label_doubt given to a record that was not training")
        changed = (~is_fac_role & ~is_doubt
                   & (clean["modeling_role"] != labeled["record_role"]))
        if changed.any():
            problems.append(f"modeling_role differs from record_role for "
                            f"{int(changed.sum())} non-facsimile records")
    if "cv_group" not in clean.columns:
        problems.append("missing column: cv_group")
    else:
        if clean["cv_group"].isna().any():
            problems.append("cv_group has missing values")
        groups_per_lot = clean.groupby("accession_lot")["cv_group"].nunique()
        if (groups_per_lot > 1).any():
            problems.append(f"{int((groups_per_lot > 1).sum())} accession lots split "
                            "across cv_groups (cv_group may only merge lots)")
    if all(column in clean.columns for column in TITLE_TEXT_COLUMNS):
        pattern = blocklist_pattern(blocked_names(labeled["Reign"]))
        for column in TITLE_TEXT_COLUMNS:
            if clean[column].dropna().str.contains(pattern).any():
                problems.append(f"{column}: a blocked name or period word remains")
    else:
        problems.append("missing column: title_text or tags_text")
    if "primary_material" in clean.columns:
        no_medium_but_material = (labeled["Medium"].isna()
                                  & (clean["primary_material"] != "unknown"))
        if no_medium_but_material.any():
            problems.append(f"primary_material set for {int(no_medium_but_material.sum())} "
                            "records without Medium")
    return problems


def main() -> None:
    """Build, validate and save the cleaned dataset."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    labeled = pd.read_csv(LABELED_PATH, low_memory=False)

    clean, text_summary = add_normalized_text(labeled)
    logger.info("Task 3.1 text normalization:\n%s", text_summary.to_string())

    clean, type_summary = add_object_types(clean)
    train_types = type_summary[type_summary["n_train"] > 0]
    logger.info("Task 3.2: %d object types (%d occur in training records); "
                "fragments %d, models %d, royal names removed from %d names",
                len(type_summary), len(train_types),
                int(clean["object_is_fragment"].sum()), int(clean["object_is_model"].sum()),
                int(clean["object_name_had_royal_name"].sum()))
    logger.info("Most common object types:\n%s",
                type_summary.head(15)[["n_records", "n_train", "cum_pct_train"]].to_string())

    clean, material_summary = add_materials(clean)
    unmatched = unmatched_parts(clean["medium_clean"])
    has_medium = clean["medium_clean"].notna()
    logger.info("Task 3.3: %d vocabulary materials; primary material unknown for %d of "
                "%d records with a Medium; %d unrecognised Medium parts (%d occurrences)",
                len(MATERIALS),
                int((has_medium & (clean["primary_material"] == "unknown")).sum()),
                int(has_medium.sum()), len(unmatched), int(unmatched.sum()))
    logger.info("Primary material family (all records):\n%s",
                clean["primary_material_family"].value_counts().to_string())

    clean, dimension_summary = add_dimensions(clean)
    logger.info("Task 3.4 dimensions:\n%s", dimension_summary.to_string())

    clean, facsimiles = add_facsimiles(clean)
    logger.info("Task 3.5: %d facsimiles; Phase 2 roles and classes of these records:\n%s",
                len(facsimiles),
                pd.crosstab(facsimiles["record_role"], facsimiles["class_label"].fillna("(none)"),
                            margins=True).to_string())
    logger.info("Training records: %d by record_role, %d by modeling_role",
                int((clean["record_role"] == "train").sum()),
                int((clean["modeling_role"] == "train").sum()))

    clean, doubts = add_date_checks(clean)
    logger.info("Task 3.6: %d training labels contradicted by their Object Date:\n%s",
                len(doubts), doubts.to_string())
    logger.info("Training records after Task 3.6: %d",
                int((clean["modeling_role"] == "train").sum()))

    clean, merges = add_cv_groups(clean)
    train = clean["modeling_role"] == "train"
    logger.info("Task 3.8: %d accession lots -> %d cv_groups in training records; "
                "%d cv_groups merge several lots:\n%s",
                clean.loc[train, "accession_lot"].nunique(),
                clean.loc[train, "cv_group"].nunique(), len(merges), merges.to_string())

    clean, title_summary = add_title_text(clean)
    logger.info("Task 4.8 title and tags text:\n%s", title_summary.to_string())

    problems = validate_clean_dataset(clean, labeled)
    if problems:
        for problem in problems:
            logger.error("Validation failed: %s", problem)
        logger.error("Nothing was saved.")
        sys.exit(1)
    logger.info("All validation checks passed (%d records, %d columns)", *clean.shape)

    clean.to_csv(CLEAN_PATH, index=False)
    OUTPUT_DIR.mkdir(exist_ok=True)
    text_summary.to_csv(TEXT_SUMMARY_PATH)
    type_summary.to_csv(OBJECT_TYPES_PATH)
    material_summary.to_csv(MATERIALS_PATH)
    unmatched.rename_axis("medium_part").rename("n_occurrences").to_csv(UNMATCHED_MATERIALS_PATH)
    dimension_summary.to_csv(DIMENSION_SUMMARY_PATH)
    facsimiles.to_csv(FACSIMILES_PATH, index=False)
    doubts.to_csv(LABEL_DOUBTS_PATH, index=False)
    merges.to_csv(CV_GROUP_MERGES_PATH)
    saved = [CLEAN_PATH, TEXT_SUMMARY_PATH, OBJECT_TYPES_PATH, MATERIALS_PATH,
             UNMATCHED_MATERIALS_PATH, DIMENSION_SUMMARY_PATH, FACSIMILES_PATH,
             LABEL_DOUBTS_PATH, CV_GROUP_MERGES_PATH]
    logger.info("Saved %s", ", ".join(str(path.relative_to(PROCESSED_DIR.parent))
                                      for path in saved))


if __name__ == "__main__":
    main()
