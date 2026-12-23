"""Task 7.6: confident errors for the student to inspect.

Selects about 30 objects that all three splits predict as the *same* wrong
period, the most confident first, with at most :data:`MAX_PER_LOT` objects per
lot and :data:`MAX_PER_CONFUSION` per confusion, so that no single lot or pair
of periods fills the list. It is a list of examples, not a random sample:
shares counted in it say nothing about all errors.

For every object it also shows the most similar training objects (split 42) as
the model sees them, i.e. by the features after scaling.

Output in ``outputs/interpretation/``:

* ``confident_errors.csv`` and ``confident_errors.html`` (cards with images);
* ``confident_errors_review.csv``: the student's verdict and note. Existing
  entries are kept when the script runs again. No label is changed by them.

Image addresses come from the Met's public Collection API, which is asked once
per object (only the object number is sent); they are kept in
``confident_errors_images.csv``. The images themselves are not downloaded.

Run from the project root:
    .venv/bin/python confident_errors.py
"""

import json
import logging
from html import escape
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances

from config import RANDOM_SEED
from error_analysis import DETAILS_PATH
from evaluation import ID_COLUMN, TARGET_COLUMN, grouped_folds, load_training_records
from fold_models import INTERPRETATION_DIR, load_fold_model
from lot_effects import add_lots

TABLE_PATH: Path = INTERPRETATION_DIR / "confident_errors.csv"
PAGE_PATH: Path = INTERPRETATION_DIR / "confident_errors.html"
REVIEW_PATH: Path = INTERPRETATION_DIR / "confident_errors_review.csv"
IMAGES_PATH: Path = INTERPRETATION_DIR / "confident_errors_images.csv"

N_OBJECTS: int = 30
MAX_PER_LOT: int = 2
MAX_PER_CONFUSION: int = 4
N_NEIGHBOURS: int = 5

API_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{}"
OBJECT_URL = "https://www.metmuseum.org/art/collection/search/{}"
# Shown to the student; the dates are for checking the label, never features.
SHOWN_COLUMNS: tuple[str, ...] = ("Title", "Object Name", "Medium", "Dimensions", "Region",
                                  "Subregion", "Locale", "Period", "Dynasty", "Object Date",
                                  "Credit Line")
VERDICTS: tuple[str, ...] = ("model", "label", "object", "unsure")

logger = logging.getLogger(__name__)


def select_errors(data: pd.DataFrame, n_objects: int = N_OBJECTS) -> pd.DataFrame:
    """The most confident errors that all splits agree on, limited per lot and confusion.

    Args:
        data: Output of :func:`lot_effects.add_lots`.

    Returns:
        One row per object: ``true``, ``predicted``, ``lot`` and
        ``confidence`` (mean confidence rank of the splits, 1 = highest).
    """
    objects = data.groupby(ID_COLUMN).agg(
        true=("true", "first"), predicted=("predicted", "first"), lot=("lot", "first"),
        answers=("predicted", "nunique"), right=("correct", "sum"),
        confidence=("confidence_rank", "mean")).reset_index()
    wrong = objects[(objects["right"] == 0) & (objects["answers"] == 1)]
    wrong = wrong.sort_values(["confidence", ID_COLUMN], ascending=[False, True])
    chosen, lots, confusions = [], {}, {}
    for row in wrong.itertuples(index=False):
        pair = (row.true, row.predicted)
        if lots.get(row.lot, 0) < MAX_PER_LOT and confusions.get(pair, 0) < MAX_PER_CONFUSION:
            chosen.append(row)
            lots[row.lot] = lots.get(row.lot, 0) + 1
            confusions[pair] = confusions.get(pair, 0) + 1
        if len(chosen) == n_objects:
            break
    columns = [ID_COLUMN, "true", "predicted", "lot", "confidence"]
    return pd.DataFrame(chosen, columns=wrong.columns)[columns].round(4)


def similar_objects(ids: pd.Series, train: pd.DataFrame) -> dict[int, list[dict]]:
    """The :data:`N_NEIGHBOURS` nearest training objects of each object, by feature distance.

    Only the training part of the fold in which the object is a test record
    is searched, so its own lot never appears.
    """
    result = {}
    for fold, (fit, test) in enumerate(grouped_folds(train, RANDOM_SEED), 1):
        part = train.iloc[test]
        part = part[part[ID_COLUMN].isin(ids)]
        if part.empty:
            continue
        prepare, known = load_fold_model(RANDOM_SEED, fold)[:-1], train.iloc[fit]
        distances = euclidean_distances(prepare.transform(part), prepare.transform(known))
        for object_id, row in zip(part[ID_COLUMN], distances):
            nearest = known.iloc[np.argsort(row, kind="stable")[:N_NEIGHBOURS]]
            result[object_id] = [{"id": n[ID_COLUMN], "name": n["Object Name"],
                                  "period": n[TARGET_COLUMN]} for _, n in nearest.iterrows()]
    return result


def fetch_image(object_id: int) -> str:
    """Address of the object's small image, or "" if the Met offers none."""
    request = Request(API_URL.format(object_id), headers={"User-Agent": "python-client"})
    with urlopen(request, timeout=20) as response:
        return json.load(response).get("primaryImageSmall") or ""


def image_addresses(ids: pd.Series, path: Path = IMAGES_PATH) -> dict[int, str]:
    """Image address per object; only objects that are not in the file are looked up.

    Without a connection the remaining objects get no image, and the next run
    asks again.
    """
    known = pd.read_csv(path).fillna("") if path.is_file() else pd.DataFrame(
        columns=[ID_COLUMN, "image"])
    addresses = dict(zip(known[ID_COLUMN], known["image"]))
    for object_id in ids:
        if object_id not in addresses:
            try:
                addresses[object_id] = fetch_image(object_id)
            except (URLError, TimeoutError, ValueError) as error:
                logger.warning("No answer for object %d: %s", object_id, error)
    pd.DataFrame(addresses.items(), columns=[ID_COLUMN, "image"]).to_csv(path, index=False)
    return addresses


def review_table(ids: pd.Series, path: Path = REVIEW_PATH) -> pd.DataFrame:
    """The review list, keeping every verdict and note that is already in the file."""
    table = pd.DataFrame({"number": range(1, len(ids) + 1), ID_COLUMN: list(ids)})
    if not path.is_file():
        return table.assign(verdict="", note="")
    old = pd.read_csv(path, dtype={"verdict": str, "note": str})
    old = old[[ID_COLUMN, "verdict", "note"]].dropna(subset=["verdict", "note"], how="all")
    lost = set(old[ID_COLUMN]) - set(ids)
    if lost:
        raise ValueError(f"{path.name} has verdicts for objects no longer selected: {sorted(lost)}")
    return table.merge(old, on=ID_COLUMN, how="left").fillna({"verdict": "", "note": ""})


def card(number: int, row: pd.Series, neighbours: list[dict], image: str) -> str:
    """One object as an HTML card."""
    link = escape(OBJECT_URL.format(row[ID_COLUMN]))
    facts = "".join(f"<dt>{column}</dt><dd>{escape(str(row[column]))}</dd>"
                    for column in SHOWN_COLUMNS if pd.notna(row[column]))
    similar = "".join(
        f'<li><a href="{escape(OBJECT_URL.format(n["id"]))}">{escape(str(n["name"]))}</a>'
        f' ({escape(n["period"])})</li>' for n in neighbours)
    picture = (f'<img src="{escape(image)}" alt="{escape(str(row["Object Name"]))}" loading="lazy">'
               if image else '<p class="none">No free image. See the museum page.</p>')
    return f"""<article id="object-{number}">
<div class="picture">{picture}</div>
<div><h2>{number}. {escape(str(row["Title"]))}</h2>
<p class="periods"><b>Catalogue:</b> {escape(row["true"])}<br>
<b>Model:</b> {escape(row["predicted"])} (confidence rank {row["confidence"]:.2f})</p>
<dl>{facts}<dt>Lot</dt><dd>{escape(row["lot"])}</dd></dl>
<p>Most similar training objects, as the model sees them:</p><ul>{similar}</ul>
<p><a href="{link}">Museum page</a></p></div></article>"""


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Confident errors</title><style>
body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem;
  color: #1f1f1e; background: #fff; }}
article {{ display: grid; grid-template-columns: 280px 1fr; gap: 1.5rem; padding: 1.5rem 0;
  border-top: 1px solid #ddd; }}
img {{ max-width: 100%; max-height: 380px; }}
h2 {{ font-size: 1.1rem; margin: 0 0 .5rem; }}
.periods {{ background: #eef5fd; padding: .5rem .75rem; }}
.none {{ color: #666; background: #f5f5f5; padding: 2rem 1rem; text-align: center; }}
dl {{ display: grid; grid-template-columns: 7.5rem 1fr; gap: .15rem .75rem; margin: 0; }}
dt {{ color: #666; }} dd {{ margin: 0; overflow-wrap: anywhere; }}
@media (max-width: 640px) {{ article {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<h1>Confident errors of the final model</h1>
<p>{count} objects that all three splits place in the same wrong period. For each one, decide:</p>
<ul><li><b>model</b>: the catalogue is convincing, the model is wrong;</li>
<li><b>label</b>: the catalogued period looks doubtful;</li>
<li><b>object</b>: the object is unusual or could belong to several periods;</li>
<li><b>unsure</b>.</li></ul>
<p>The examples were chosen for high confidence, at most {per_lot} per accession lot. They are not a
random sample.</p>
{cards}
</body></html>
"""


def main() -> None:
    """Select the objects and write the table, the page and the review list."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train = load_training_records()
    chosen = select_errors(add_lots(pd.read_csv(DETAILS_PATH), train))
    table = chosen.merge(train[[ID_COLUMN, *SHOWN_COLUMNS]], on=ID_COLUMN, validate="one_to_one")
    ids = table[ID_COLUMN]
    review = review_table(ids)
    neighbours, images = similar_objects(ids, train), image_addresses(ids)
    table["similar_periods"] = ["; ".join(n["period"] for n in neighbours[i]) for i in ids]
    table.insert(0, "number", range(1, len(table) + 1))
    table.to_csv(TABLE_PATH, index=False)
    review.to_csv(REVIEW_PATH, index=False)
    cards = "\n".join(card(row["number"], row, neighbours[row[ID_COLUMN]],
                           images.get(row[ID_COLUMN], "")) for _, row in table.iterrows())
    PAGE_PATH.write_text(PAGE.format(count=len(table), per_lot=MAX_PER_LOT, cards=cards),
                         encoding="utf-8")
    logger.info("%d objects from %d lots, %d with an image; %d already reviewed", len(table),
                table["lot"].nunique(), sum(bool(images.get(i)) for i in ids),
                (review["verdict"] != "").sum())


if __name__ == "__main__":
    main()
