# Predicting the Historical Period of Egyptian Art Objects

Data Mining final project, Fudan University, December 2026
Maryam Lotfy Soliman

**Question:** How well can an object's period be predicted from its material, type, size and context, and what do the model's errors reveal about the collection?

The project uses the 28,159 Egyptian Art records of the Metropolitan Museum of Art. The models read only the written catalogue record (no photos) and choose one of 11 periods, from Prehistoric to Roman.

## Main results

| | Macro F1 | Accuracy |
|---|---|---|
| Always answer "New Kingdom" | 0.06 | 51% |
| **Final model: SVM with RBF kernel** | **0.54** | **71%** |

![Macro F1 of the eight models](outputs/figures/model_comparison.png)

- **What helps most is the find place.** Material, type and size alone give a Macro F1 of 0.30. Adding the find place raises it to 0.48.
- **A random test split would be misleading.** Objects that entered the museum together (an *accession lot*) are often near copies. A random split puts them in both training and test, and the scores rise by 0.16 to 0.33. Here a lot is always kept on one side.
- **Many errors come from the collection, not from the periods.** Objects without a recorded find region are 25% of the data and 42% of the errors. One tomb (Nespekashuty) causes 81% of the cases where a Late Period object is called Middle Kingdom.
- **Only 29% of the errors go to a neighbouring period**, against 19% expected by chance.

![Where the objects of each period go](outputs/figures/final_confusion.png)

## How it works

1. **Labels.** 348 different period texts are mapped to 11 classes. 23,208 records have one certain period and are used for training. Records with several possible periods are kept for a separate check.
2. **Cleaning.** Object types, materials and sizes are extracted from free text. 407 modern copies of ancient walls are removed from training.
3. **Features.** About 700 features in seven groups: material, object type, size, find context, acquisition, documentation and title words.
4. **No leakage.** Dates, dynasties, reigns, royal names and gallery numbers are never given to the models, because they reveal the answer.
5. **Evaluation.** Five-fold cross-validation grouped by accession lot, repeated with three different splits. Settings are tuned inside the training part only.
6. **Interpretation.** Error analysis, feature importance, association rules, missing data and the structure of the lots.

Eight classifiers are compared: decision tree, Naive Bayes, two versions of k-nearest neighbours, linear SVM, RBF SVM, random forest and a neural network.

## Run the project

Python 3.12 is needed.

```bash
git clone https://github.com/maryamlotfy/egyptian-art-period-prediction.git
cd egyptian-art-period-prediction
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download `MetObjects.csv` (about 340 MB) from the [Met Open Access repository](https://github.com/metmuseum/openaccess) and put it in `data/raw/`. Then run the scripts in order:

| Script | What it does |
|---|---|
| `run_01_subset.py` | Selects the Egyptian Art records |
| `run_02_labels.py` | Maps the period texts to 11 classes |
| `run_03_clean.py` | Cleans types, materials, sizes, dates and titles |
| `run_04_features.py` | Builds the features in each fold and counts them |
| `run_05_models.py` | Trains and tests the models with default settings |
| `run_06_evaluation.py` | Random against grouped split, tuning, feature tests, final model (about 4.5 hours) |
| `run_07_interpretation.py` | Analyses the errors |
| `run_08_supporting.py` | Association rules, missing data, lot structure |

The result tables and figures are already in `outputs/`, so they can be read without running anything.

Tests: `pytest`

## Where to find things

| Path | Content |
|---|---|
| `run_01` … `run_08` | The pipeline, in order. Each script only calls the modules below |
| `period_text.py`, `period_mapping.py`, `build_labeled_dataset.py` | From period text to class |
| `text_cleaning.py`, `object_types.py`, `materials.py`, `dimensions.py`, `dates.py`, `facsimiles.py`, `title_text.py`, `build_clean_dataset.py` | Cleaning |
| `accession.py`, `acquisition.py`, `locale_kinds.py`, `features.py` | Lots and features |
| `models.py`, `evaluation.py`, `tuning.py`, `repeat_seeds.py`, `final_model.py` | Models and evaluation |
| `compare_splits.py`, `label_permutation.py`, `feature_experiments.py` | Checks for leakage and feature value |
| `error_analysis.py`, `lot_effects.py`, `documentation_bias.py`, `range_check.py`, `confident_errors.py` | Error analysis |
| `association_rules.py`, `missing_patterns.py`, `collection_structure.py` | Supporting analyses |
| `main.py`, `explore2.py`, `explore3.py` | First exploration of the data (`main.py` is still used by step 1) |
| `outputs/` | Result tables (CSV) and figures |
| `tests/` | Unit tests |
| `docs/DATA_DICTIONARY.md` | Meaning of every derived column and feature |
| `docs/` | Project proposal |

`outputs/evaluation/superseded_same_split_seeds/` holds an early run whose three splits were almost identical. It is kept for the record and is not used.

## Limitations

- The results describe the collection of one museum, not ancient Egypt.
- The museum's period is treated as the truth, although some dates may be wrong.
- Records with rough dates are not in the main test, so the scores apply to the better documented part of the collection.
- The final model was chosen after comparing eight models on the same folds, so its score may be slightly optimistic.

## Data

The Metropolitan Museum of Art Open Access CSV, published under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The raw file is not included in this repository.
