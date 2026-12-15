# Data Dictionary

Describes the datasets the project produces and every derived column.
Only implemented columns are listed. Original Met fields will be documented
in detail as they are cleaned and used (Phases 3–4).

## Datasets

| File | Created by | Rows | Contents |
|---|---|---|---|
| `data/raw/MetObjects.csv` | download (not in git) | 503,207 | Original Met Open Access file. Never modified. |
| `processed/met_egyptian_raw_subset.csv` | `main.py` | 28,159 | Department = Egyptian Art; original 54 columns, unchanged. |
| `processed/egyptian_labeled.csv` | `build_labeled_dataset.py` | 28,159 | The subset's 54 original columns (unchanged, same order) + 17 label columns below. Input to Phase 3. |
| `processed/egyptian_clean.csv` | `build_clean_dataset.py` | 28,159 | All 71 columns of `egyptian_labeled.csv`, unchanged, + Phase 3 cleaned columns below. |

`processed/` is not in git; rebuild it with `main.py`, then
`build_labeled_dataset.py`, then `build_clean_dataset.py`.

## Label columns in `egyptian_labeled.csv`

All are derived from the `Period` field (and, for `accession_lot`, from
`Object Number`). **None of them may be used as a model feature**: they encode
the target. `accession_lot` is used only to group cross-validation folds.

| Column | Type | Meaning | Example |
|---|---|---|---|
| `period_normalized` | text | `Period` after formatting cleanup (whitespace, dashes) | `Late Period–Ptolemaic Period` |
| `period_corrected` | text | after documented typo corrections and range expansions | `Second Intermediate Period` (from "Intermdiate") |
| `eras_mentioned` | text | all eras the string refers to, oldest first, `; `-separated | `Late Period; Ptolemaic Period` |
| `era_start`, `era_end` | text | earliest and latest era mentioned | `Late Period`, `Ptolemaic Period` |
| `n_eras` | integer | number of distinct eras mentioned | `2` |
| `mapping_status` | category | `single_era`, `multi_era`, `modern_or_copy`, `undated`, `parallel_culture` | `multi_era` |
| `major_period` | text / empty | the era, only when `mapping_status = single_era` (15 possible eras) | `Neolithic` |
| `parallel_culture` | text / empty | `Nubian` or `Levantine` when named | `Nubian` |
| `is_uncertain` | boolean | "?", "probably", "possibly", "perhaps" | `True` for "Late Period ?" |
| `has_open_bound` | boolean | "or later", "or earlier", "later than" | `True` for "Roman Period or later" |
| `has_alternative` | boolean | "A or B" | `True` for "Ptolemaic or Roman Period" |
| `has_range` | boolean | "A–B", "A to B", "A and B" | `True` |
| `label_group` | category | how trustworthy the label is: `certain_single`, `uncertain_single`, `open_bound_single`, `multi_era`, `modern_or_copy`, `parallel_culture`, `undated` | `certain_single` |
| `record_role` | category | what the record is used for: `train`, `range_check`, `separate_analysis`, `excluded` | `train` (Phase 3 refines it as `modeling_role`) |
| `class_label` | category / empty | **the classification target**, one of 11 classes; filled only when `record_role = train` | `Prehistoric` (for a Neolithic record) |
| `accession_lot` | text | first two parts of `Object Number` (Phase 2 rule; for cross-validation use `cv_group`, Task 3.8) | `30.8` |

### The 11 classes (`class_label`)

Prehistoric (Paleolithic + Neolithic), Predynastic, Early Dynastic,
Old Kingdom, Middle Kingdom, Second Intermediate Period, New Kingdom,
Third Intermediate Period, Late Period, Ptolemaic Period, Roman Period.

Counts: `outputs/class_distribution.csv`; figure:
`outputs/figures/class_distribution.png`.

## Cleaned columns in `egyptian_clean.csv` (Phase 3)

### Task 3.1 — normalized text

`<column>_clean` for Object Name, Title, Medium, Dimensions, Credit Line,
Geography Type, Country, Region, Subregion, Locale, Locus, Excavation and Tags
(e.g. `object_name_clean`, `credit_line_clean`). Each holds the original value
after `normalize_text()`: HTML removed, whitespace and line breaks collapsed,
dangling end separators removed, empty → missing. Capitalisation and the `|`
multi-value separator are kept. Type: text (missing where the original was
missing or blank).

### Task 3.2 — object type

| Column | Type | Meaning | Example |
|---|---|---|---|
| `object_type` | text | Kind of object from Object Name (lower-case, singular, no fragment/model words, no royal names); `unknown` if Object Name is missing | "Relief fragments (47)" → `relief` |
| `object_is_fragment` | bool | Object Name says it is a fragment | True |
| `object_is_model` | bool | Object Name says it is a model ("Model boat") | False |
| `object_name_had_royal_name` | bool | A royal name was removed from the type (audit column, **not a feature**) | "Head of Akhenaten" → True |

Counts and examples per type: `outputs/object_types.csv`.

### Task 3.3 — materials (from Medium)

| Column | Type | Meaning | Example ("Wood, gesso, paint, gold leaf") |
|---|---|---|---|
| `materials` | text | All recognised materials, canonical names, `\|`-joined, text order; missing if none | `wood\|gesso\|paint\|gilding` |
| `n_materials` | int | Number of recognised materials | 4 |
| `primary_material` | text | First *body* material (`unknown` if none) | `wood` |
| `primary_material_family` | text | Family of the primary material: stone, faience, ceramic, metal, glass, plant, textile, animal, composite, modern, surface, unknown | `plant` |
| `has_paint` / `has_ink` / `has_gilding` / `has_glaze` | bool | Surface treatment named in Medium | True / False / True / False |
| `medium_is_uncertain` | bool | Medium expresses doubt ("?", "Ivory or bone") | False |
| `medium_mentions_modern` | bool | Medium mentions modern parts or restoration | False |

Vocabulary and counts: `outputs/materials.csv`; unrecognised parts:
`outputs/material_unmatched_parts.csv`.

### Task 3.4 — sizes (from Dimensions)

| Column | Type | Meaning | Example ("H. 11 × W. 3.8 cm, 5.4 kg") |
|---|---|---|---|
| `dim_height_cm`, `dim_width_cm`, `dim_length_cm`, `dim_depth_cm`, `dim_thickness_cm`, `dim_diameter_cm` | float | First labelled value of each dimension, in cm; NaN if not given | 11.0, 3.8, NaN, … |
| `weight_g` | float | First weight, in grams | 5400.0 |
| `dim_max_cm` | float | Largest linear size anywhere in the text (labelled or not) | 11.0 |
| `dim_n_measurements` | int | Number of measurements read (after frame/mount removal) | 3 |
| `dim_has_repeated_label` | bool | A dimension appears more than once (several parts) | False |
| `dim_unit_assumed` | bool | Text gave numbers only; cm was assumed (student decision) | False |
| `dim_parse_status` | text | parsed / unlabeled_only / no_measurement / missing | parsed |

Summary: `outputs/dimension_parse_summary.csv`.

### Task 3.5 — facsimiles

| Column | Type | Meaning | Example ("Facsimile, Nakht (TT 52)", "Tempera on paper") |
|---|---|---|---|
| `is_facsimile` | bool | Modern painted copy of an ancient wall (rule in METHODOLOGY.md §3.5) | True |
| `modeling_role` | text | `record_role`, except facsimiles get `facsimile` and date-contradicted labels get `label_doubt` (Task 3.6). **Use `modeling_role == "train"` to select training records from Phase 4 on.** | facsimile |

`record_role` and `class_label` are unchanged; a facsimile keeps the class of
the original painting (for Phase 7 analysis only). Review list:
`outputs/facsimiles.csv`.

### Task 3.6 — date checks

| Column | Type | Meaning | Example |
|---|---|---|---|
| `date_doubt_reason` | text / empty | For former training records only: `outside_class` (Object Date outside the class's range, METHODOLOGY.md §3.6) or `modern_date`; empty otherwise | outside_class |

`modeling_role` gains the value `label_doubt` (6 records). Review list:
`outputs/label_doubts.csv`. **`Object Begin Date` / `Object End Date` are
unreliable** (they often disagree with `Object Date`); use the text.

### Task 3.8 — cross-validation groups

| Column | Type | Meaning | Example ("11.165a") |
|---|---|---|---|
| `cv_group` | text | Group for grouped cross-validation: `accession_lot` with a part suffix removed, so the parts of one object share a group. **Use this, not `accession_lot`, from Phase 6 on.** | 11.165 |

Merged lots are listed in `outputs/cv_group_merges.csv`.

### Task 4.8 — title and tags text (added by `build_clean_dataset.py`)

| Column | Type | Meaning | Example |
|---|---|---|---|
| `title_text` | text | `title_clean` lower-cased, with royal names (Reign list + Task 3.2 and 4.8 additions), the Aten and period words removed (title_text.py) | "Ring Inscribed with the Throne Name of Amenhotep III" -> "ring inscribed with the throne name of" |
| `tags_text` | text | `tags_clean` lower-cased, `\|`-separated, without "MK-Kings" and without tags containing a blocked name | "Kings\|Heads\|MK-Kings" -> "kings\|heads" |

## Model features (Phase 4)

Features are not stored as columns of a dataset: they are produced inside
each cross-validation fold by the transformers in `features.py`. Output
feature names have the form `block__value`. Actual counts per fold:
`outputs/feature_counts.csv`; fold-1 list: `outputs/feature_names_fold1.csv`.

The main model uses `main_feature_transformer()` (Task 4.9), which joins
groups A–G; its feature names get the group as an extra prefix
(`<group>__<block>__<value>`, e.g. `G_title_text__title__scarab`). Total
features per fold: 714/681/715/682/718. Groups F2 and L are not part of it.

### Group A — material (Task 4.1, `material_transformer`)

| Block | Source column | Type | Meaning | Example feature |
|---|---|---|---|---|
| `material` | `primary_material` | 0/1 | the primary material is this value (rare → `..._infrequent_sklearn`) | `material__primary_material_faience` |
| `material_family` | `primary_material_family` | 0/1 | the primary material's family | `material_family__primary_material_family_stone` |
| `contains` | `materials` | 0/1 | Medium names this material (several may be 1) | `contains__paint` |
| `n_materials` | `n_materials` | integer | number of materials named | `n_materials__n_materials` |

112–124 features depending on the fold.

### Group B — object type (Task 4.2, `object_type_transformer`)

| Block | Source column | Type | Meaning | Example feature |
|---|---|---|---|---|
| `object_type` | `object_type` | 0/1 | the object type is this value (rare or unseen → `..._infrequent_sklearn`) | `object_type__object_type_scarab` |
| `object_flags` | `object_is_fragment`, `object_is_model` | 0/1 | the object is a fragment / a model | `object_flags__object_is_fragment` |

99–107 features depending on the fold. `object_name_had_royal_name` is not
a group-B input (see METHODOLOGY.md §4.2).

### Group C — size (Task 4.3, `size_transformer`)

| Block | Source column | Type | Meaning | Example feature |
|---|---|---|---|---|
| `size` | `dim_max_cm` | float | log10 of the largest size in cm (0 = 1 cm, 1 = 10 cm); missing → training-fold median | `size__log10_dim_max_cm` |
| `size_missing` | `dim_max_cm` | 0/1 | the size was missing | `size_missing__missingindicator_dim_max_cm` |

2 features in every fold.

### Group D — find context (Task 4.4, `find_context_transformer`)

| Block | Source column | Type | Meaning | Example feature |
|---|---|---|---|---|
| `region` | `region_clean` | 0/1 | the region is this value (`missing`, or rare → `..._infrequent_sklearn`) | `region__region_clean_Memphite Region` |
| `subregion` | `subregion_clean` | 0/1 | the subregion (site) is this value | `subregion__subregion_clean_Lisht North` |
| `locale_kind` | `locale_clean` | 0/1 | the kind of place (palace, pyramid, temple, tomb, cemetery, settlement, quarry, other, missing); never the Locale name | `locale_kind__locale_kind_tomb` |

57–65 features depending on the fold.

### Group E — acquisition (Task 4.5, `acquisition_transformer`)

| Block | Source column | Type | Meaning | Example feature |
|---|---|---|---|---|
| `acquisition_method` | `credit_line_clean` | 0/1 | how the Met acquired the object (gift, bequest, purchase, fund, museum_accession, other, missing); never the donor | `acquisition_method__acquisition_method_gift` |
| `excavator` | `excavation_clean` | 0/1 | who excavated, without the season (`missing` = not excavated or not recorded; rare → `..._infrequent_sklearn`) | `excavator__excavator_MMA` |
| `accession_year` | `AccessionYear` | number | year the Met acquired the object; missing → training-fold median | `accession_year__AccessionYear` |
| `accession_year_missing` | `AccessionYear` | 0/1 | 1 if the year was missing | `accession_year_missing__missingindicator_AccessionYear` |

29–32 features depending on the fold.

### Group F — documentation (Task 4.6, `documentation_transformer`)

| Block | Source column | Type | Meaning | Example feature |
|---|---|---|---|---|
| `medium_flags` | `medium_is_uncertain`, `medium_mentions_modern` | 0/1 | Medium is uncertain / names a modern restoration | `medium_flags__medium_is_uncertain` |
| `dim_count` | `dim_n_measurements` | number | measurements in Dimensions (0 if missing) | `dim_count__dim_n_measurements` |
| `dim_flags` | `dim_has_repeated_label` | 0/1 | a measurement label repeats | `dim_flags__dim_has_repeated_label` |
| `dim_unlabeled` | `dim_parse_status` | 0/1 | numbers without labels ("unlabeled_only") | `dim_unlabeled__dim_unlabeled_only` |
| `provenance` | `geography_type_clean` | 0/1 | find spot marked "Probably / Possibly / Said to be ... from" | `provenance__provenance_uncertain` |

6 features in every fold.

### Group G — title text and tags (Task 4.8, `title_text_transformer`)

| Block | Source columns | Type | Meaning | Example feature |
|---|---|---|---|---|
| `title` | `title_text` (+ `cv_group`, used only to choose words) | 0/1 per word | the word occurs in the cleaned title | `title__scarab` |
| `tags` | `tags_text` (+ `cv_group`, used only to choose tags) | 0/1 per tag | the record has this subject tag | `tags__hieroglyphs` |

A word or tag gets a feature only if, in the training fold, it occurs in
at least 20 records and in at least 5 different `cv_group`s
(`GroupSpreadVocabulary`). Features per fold: title 350/335/352/325/356,
tags 34/34/37/33/33 (total 358–389).

### Group F2 — record metadata, diagnostic only (Task 4.6, `record_metadata_transformer`)

Not part of the main model; used only in a Phase 6 experiment.

| Block | Source column | Type | Meaning | Example feature |
|---|---|---|---|---|
| `record_flags` | `Is Public Domain`, `Is Highlight` | 0/1 | Met's image-rights and highlight flags | `record_flags__Is Public Domain` |
| `has_wikidata` | `Object Wikidata URL` | 0/1 | the object has a Wikidata item | `has_wikidata__has_wikidata` |
| `has_tags` | `tags_clean` | 0/1 | subject tags exist (content not used) | `has_tags__has_tags` |

4 features in every fold.

### Group L — leakage probe (Task 4.7, `leakage_probe_transformer`)

Never in the main model or in group F2; used only in the Phase 6 leakage
experiment (registered in `report_features.LEAKAGE_PROBES`).

| Block | Source column | Type | Meaning | Example feature |
|---|---|---|---|---|
| `gallery` | `Gallery Number` | one-hot | gallery where the object is shown; `missing` = not on display | `gallery__gallery_122` |
| `timeline` | `Is Timeline Work` | 0/1 | chosen for the Met's Timeline of Art History | `timeline__Is Timeline Work` |

29–31 features per fold (gallery 28–30, timeline 1).
