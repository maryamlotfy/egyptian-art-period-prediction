# Data Dictionary

Describes the datasets the project produces and every derived column.
Only implemented columns are listed. Original Met fields will be documented
in detail as they are cleaned and used (Phases 3–4).

## Datasets

| File | Created by | Rows | Contents |
|---|---|---|---|
| `data/raw/MetObjects.csv` | download (not in git) | 503,207 | Original Met Open Access file. Never modified. |
| `processed/met_egyptian_raw_subset.csv` | `main.py` | 28,159 | Department = Egyptian Art; original 54 columns, unchanged. |
| `processed/egyptian_labeled.csv` | `build_labeled_dataset.py` | 28,159 | The subset's 54 original columns (unchanged, same order) + 17 label columns below. **Starting point for Phase 3.** |

`processed/` is not in git; rebuild it with `main.py` then
`build_labeled_dataset.py`.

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
| `record_role` | category | what the record is used for: `train`, `range_check`, `separate_analysis`, `excluded` | `train` |
| `class_label` | category / empty | **the classification target**, one of 11 classes; filled only when `record_role = train` | `Prehistoric` (for a Neolithic record) |
| `accession_lot` | text | first two parts of `Object Number` (provisional rule; see `accession.py`) | `30.8` |

### The 11 classes (`class_label`)

Prehistoric (Paleolithic + Neolithic), Predynastic, Early Dynastic,
Old Kingdom, Middle Kingdom, Second Intermediate Period, New Kingdom,
Third Intermediate Period, Late Period, Ptolemaic Period, Roman Period.

Counts: `outputs/class_distribution.csv`; figure:
`outputs/figures/class_distribution.png`.
