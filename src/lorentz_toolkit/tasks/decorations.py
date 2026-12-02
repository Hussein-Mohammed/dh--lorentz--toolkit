"""Find the described decorations: for each item, a description of a decoration, the page of its manuscript that
holds it, and a box around the decoration on that page.

A submission gives, by the items' `id`, an answer `{"page": "m0001-0042", "box": [x, y, w, h]}`, the page one of the
item's manuscript's and the box, optional, in its image's pixels. Two scores: the page accuracy, the share of the items
whose page is right; and the region accuracy, the share whose page is right and whose box overlaps the decoration's by
at least half (IoU >= 0.5), boxes compared as the colophons' are.
"""

import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from lorentz_toolkit import data, geometry
from lorentz_toolkit.tasks import Leaderboard, Score, leaderboard_lines

NAME = "decorations"
TITLE = "Find the described decorations"
LEADERBOARDS = (
    Leaderboard(
        id="decorations-location",
        title="Decorations — location",
        metric="page_accuracy",
        score="value",
        label="Page accuracy",
    ),
    Leaderboard(
        id="decorations-region",
        title="Decorations — region",
        metric="region_accuracy",
        score="region_accuracy",
        label="Region accuracy",
        columns=(("mean_iou", "Mean IoU"),),
    ),
)
THRESHOLD = 0.5

# All of them shown to participants: nothing by manuscript or library.
PUBLIC_DIAGNOSTICS = (
    "page_accuracy",
    "region_accuracy",
    "items",
    "right_pages",
    "right_regions",
    "boxes_given",
    "mean_iou",
    "random_page_accuracy",
)
# What the scoring service needs beside test's answers: test's pages, to check an answer's page and box.
SCORING_FILES = {"pages.jsonl": "test/metadata.jsonl"}
# What the validator calls a record of each split.
RECORDS = {"train": "image", "dev": "item", "test": "item"}

ITEM_KEYS = ("id", "manuscript", "description", "context", "rkd_photos")
PAGE_KEYS = ("id", "file_name", "width", "height", "manuscript")
TRAIN_KEYS = ("id", "file_name", "description", "manuscript", "source")
ANSWER_KEYS = ("page", "box", "source")

# The baseline `random` draws each item's page with this seed and the item's id.
SEED = 2026

Item = Mapping[str, Any]
Answer = dict[str, Any]
Predictions = Mapping[str, Mapping[str, Any]]


def load(folder: str | Path, split: str) -> list[dict[str, Any]]:
    """Dev's or test's items from `<split>/items.jsonl`, in order, each with `pages`, its manuscript's pages from
    `<split>/metadata.jsonl` in order (each with `image_path`, its image's absolute path), and `rkd_photo_paths`,
    its photos' absolute paths. Train gives its images' lines from `train/metadata.jsonl`, each with `image_path`."""
    if split == "train":
        records = data.load(folder, split)
        for record in records:
            if isinstance(record.get("page_file_name"), str):
                record["page_image_path"] = str(Path(folder).resolve() / split / record["page_file_name"])
        return records
    split_folder = Path(folder).resolve() / split
    items = data.read_jsonl(split_folder / "items.jsonl")
    pages = _by_manuscript(data.load(folder, split))
    for item in items:
        item["pages"] = pages.get(item.get("manuscript"), [])
        item["rkd_photo_paths"] = [str(split_folder / photo) for photo in item.get("rkd_photos") or []]
    return items


def answers(folder: str | Path | None, split: str = "dev", answers_file: str | Path | None = None) -> dict[str, dict]:
    """The answers by the items' `id`: each item's `manuscript`, `page`, `box`, the page's `width` and `height`, and
    `pages`, its manuscript's pages.

    Dev's come from its items; test's from `answers_file`, which only the organisers have. The pages come from the
    folder, or, without one, from `pages.jsonl` beside the answers file.
    """
    if answers_file is not None:
        records = data.read_jsonl(answers_file)
        pages_file = (
            Path(answers_file).parent / "pages.jsonl" if folder is None else Path(folder) / split / "metadata.jsonl"
        )
    elif split == "test":
        raise ValueError("Test's answers aren't in the task's folder: give the answers file.")
    else:
        records = data.read_jsonl(Path(folder) / split / "items.jsonl")
        pages_file = Path(folder) / split / "metadata.jsonl"
    pages = _by_manuscript(data.read_jsonl(pages_file))
    result = {}
    for record in records:
        manuscript = pages.get(record["manuscript"], [])
        page = next((page for page in manuscript if page["id"] == record["page"]), {})
        result[record["id"]] = {
            "manuscript": record["manuscript"],
            "page": record["page"],
            "box": record["box"],
            "width": record.get("width", page.get("width")),
            "height": record.get("height", page.get("height")),
            "pages": manuscript,
        }
    return result


def check_submission(predictions: Any, items: Mapping[str, Item] | Iterable[Item]) -> list[str]:
    """The submission's problems, as sentences; none when it can be scored.

    `items`: the split's items by `id` (as `answers` gives them), or its items as `load` gives them; each needs its
    `manuscript` and `pages`. An item without an answer isn't a problem: it counts as wrong.
    """
    if not isinstance(items, Mapping):
        items = {item["id"]: item for item in items}
    if not isinstance(predictions, Mapping):
        return ["The submission isn't a mapping of the items' ids to their answers."]
    manuscripts: dict[str, dict[str, Any]] = {}  # each manuscript's pages by id, as they're needed
    problems = []
    for item_id, answer in predictions.items():
        if item_id not in items:
            problems.append(f"Item {item_id!r} isn't one of the split's items.")
            continue
        if not isinstance(answer, Mapping) or "page" not in answer:
            problems.append(f'Item {item_id}: not an answer: give {{"page": "m0001-0042", "box": [x, y, w, h]}}.')
            continue
        item = items[item_id]
        if item["manuscript"] not in manuscripts:
            manuscripts[item["manuscript"]] = {page["id"]: page for page in item["pages"]}
        page = manuscripts[item["manuscript"]].get(answer["page"]) if isinstance(answer["page"], str) else None
        if page is None:
            problems.append(f"Item {item_id}: {answer['page']!r} isn't a page of its manuscript, {item['manuscript']}.")
            continue
        if answer.get("box") is not None:
            problem = data.box_problem(answer["box"], page["width"], page["height"])
            if problem:
                problems.append(f"Item {item_id}: {problem}.")
    return problems


def evaluate(predictions: Predictions, answers: Mapping[str, Item]) -> Score:
    """The predictions' page accuracy and region accuracy, with diagnostics.

    The diagnostics: the counts of items, right pages, right regions and boxes given; the mean IoU over the items
    whose page is right (0 for one without a box); and a random page's accuracy, the mean over the items of one over
    their manuscript's page count.
    Raises `ValueError` when `check_submission` finds problems.
    """
    problems = check_submission(predictions, answers)
    if problems:
        more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
        raise ValueError("The predictions can't be scored: " + " ".join(problems[:3]) + more)
    counts: Counter[str] = Counter()
    ious = []
    chance = 0.0
    for item_id, truth in answers.items():
        chance += 1 / len(truth["pages"]) if truth["pages"] else 0.0
        answer = predictions.get(item_id)
        if answer is None:
            continue
        box = answer.get("box")
        counts["boxes_given"] += box is not None
        if answer["page"] != truth["page"]:
            continue
        overlap = geometry.iou(box, truth["box"], truth["width"], truth["height"]) if box is not None else 0.0
        ious.append(overlap)
        counts["right_regions"] += overlap >= THRESHOLD
    items = len(answers)
    page_accuracy = len(ious) / items if items else 0.0
    diagnostics = {
        "page_accuracy": page_accuracy,
        "region_accuracy": counts["right_regions"] / items if items else 0.0,
        "items": items,
        "right_pages": len(ious),
        "right_regions": counts["right_regions"],
        "boxes_given": counts["boxes_given"],
        "mean_iou": sum(ious) / len(ious) if ious else 0.0,
        "random_page_accuracy": chance / items if items else 0.0,
    }
    return Score(value=page_accuracy, higher_is_better=True, diagnostics=diagnostics)


def summary(score: Score) -> str:
    """Each leaderboard's score and the main diagnostics, in four lines."""
    d = score.diagnostics
    return "\n".join(
        [
            *leaderboard_lines(LEADERBOARDS, score),
            f"mean IoU on the right pages {d['mean_iou']:.4f}; "
            f"a random page's accuracy {d['random_page_accuracy']:.4f}",
            f"{d['items']} items: {d['right_pages']} right pages, {d['right_regions']} right regions; "
            f"{d['boxes_given']} boxes given",
        ]
    )


def predict(items: Iterable[Item], method: Callable[[Item], Answer]) -> dict[str, Answer]:
    """A method's answer for every item, in the submission format: `{id: {"page": ..., "box": [x, y, w, h]}}`."""
    return {item["id"]: method(item) for item in items}


def random_page(item: Item) -> Answer:
    """A page of the item's manuscript drawn at random, the same for an item whatever the others, with a box over its
    middle: a tenth of the page's width and height in from each side."""
    page = random.Random(f"{SEED}-{item['id']}").choice(item["pages"])
    x, y = round(page["width"] / 10), round(page["height"] / 10)
    return {"page": page["id"], "box": [x, y, page["width"] - 2 * x, page["height"] - 2 * y]}


def baselines(folder: str | Path | None = None) -> dict[str, Callable[[Item], Answer]]:
    """The baselines by name; they need nothing from the task's folder."""
    return {"random": random_page}


def check_page(record: Mapping[str, Any], split: str) -> list[str]:
    """The problems of one record, for the validator: a train image's line, or a dev or test item."""
    if split == "train":
        missing = data.missing_keys(record, TRAIN_KEYS)
        if missing:
            return missing
        problems = [] if Path(record["image_path"]).is_file() else ["its image is missing"]
        if record.get("page_image_path") and not Path(record["page_image_path"]).is_file():
            problems.append("its page's image is missing")
        return problems
    missing = data.missing_keys(record, ITEM_KEYS)
    if missing:
        return missing
    problems = []
    if not record["pages"]:
        problems.append(f"its manuscript, {record['manuscript']}, has no pages")
    problems.extend(f"its photo {photo} is missing" for photo in record["rkd_photo_paths"] if not Path(photo).is_file())
    if split == "test":
        given = [key for key in ANSWER_KEYS if key in record]
        if given:
            problems.append(f"it gives its {', '.join(given)}, which test's items mustn't")
    elif "page" not in record or "box" not in record:
        problems.append("it has no page or box")
    elif record["pages"]:
        problems.extend(_answer_problems(record, record["pages"]))
    return problems


def check_answers(answers: Mapping[str, Item], items: Iterable[Item]) -> list[str]:
    """The problems of the test answers against the test items they cover, for the validator."""
    by_id = {item["id"]: item for item in items}
    problems = []
    for item_id, answer in answers.items():
        if item_id not in by_id:
            continue
        item = by_id[item_id]
        if answer["manuscript"] != item["manuscript"]:
            problems.append(f"Item {item_id}: the answers give another manuscript than its record.")
            continue
        problems.extend(f"Item {item_id}: {problem}." for problem in _answer_problems(answer, item["pages"]))
        page = next((page for page in item["pages"] if page["id"] == answer["page"]), None)
        if page is not None and (answer["width"], answer["height"]) != (page["width"], page["height"]):
            problems.append(f"Item {item_id}: the answers give its page another size than its record.")
    return problems


def check_folder(folder: str | Path) -> list[str]:
    """The problems of dev's and test's pages: their records, their ids unique, and their images there and of their
    records' size."""
    problems = []
    ids: Counter[str] = Counter()
    for split in ("dev", "test"):
        try:
            pages = data.load(folder, split)
        except (OSError, ValueError) as error:
            problems.append(f"{split}: its pages can't be read ({error}).")
            continue
        for page in pages:
            ids[page.get("id")] += 1
            found = data.missing_keys(page, PAGE_KEYS) or data.image_problems(page)
            problems.extend(f"{split}, page {page.get('id')}: {problem}." for problem in found)
    repeated = sorted(str(page_id) for page_id, count in ids.items() if count > 1)
    if repeated:
        problems.append(f"{len(repeated)} page ids are given twice or more: {', '.join(repeated[:5])}.")
    return problems


def _by_manuscript(pages: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The pages by their manuscript, in order."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for page in pages:
        grouped.setdefault(page.get("manuscript"), []).append(page)
    return grouped


def _answer_problems(answer: Mapping[str, Any], pages: Iterable[Mapping[str, Any]]) -> list[str]:
    """The problems of an answer of the data: its page one of its manuscript's, its box inside it."""
    page = next((page for page in pages if page["id"] == answer["page"]), None)
    if page is None:
        return [f"its page {answer['page']!r} isn't one of its manuscript's"]
    if not data.inside(answer["box"], page["width"], page["height"]):
        return ["its box isn't [x, y, w, h] inside its page"]
    return []
