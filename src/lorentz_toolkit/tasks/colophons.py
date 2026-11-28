"""Find the colophons: for every page, a region for each colophon on it.

A submission gives, by the pages' `id`, a list of regions, `{"box": [x, y, w, h]}` or `{"polygon": [[x, y], ...]}`,
in the page image's pixels. A colophon is found when a region overlaps it by at least half (IoU >= 0.5), each region
finding one colophon at most; the score is F1 over all colophons.
"""

import json
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from lorentz_toolkit import geometry
from lorentz_toolkit.tasks import Score

NAME = "colophons"
TITLE = "Find the colophons"
METRIC = "f1_iou_0.5"
HEADLINE = "F1 at IoU 0.5"
THRESHOLD = 0.5
OTHER_THRESHOLDS = (0.25, 0.75)

# At most this many regions a page: pages hold one to three colophons, and the cap bounds scoring's cost.
MAX_REGIONS = 20

# The diagnostics shown to participants for a test score. Those by manuscript and by feature stay with the organisers:
# shown, they would reveal how many colophons each group of test pages holds.
PUBLIC_DIAGNOSTICS = (
    "precision",
    "recall",
    "f1_iou_0.25",
    "f1_iou_0.75",
    "mean_iou",
    "pages",
    "colophons",
    "predictions",
    "true_positives",
    "false_positives",
    "misses",
)
# Those the leaderboard shows beside the headline.
LEADERBOARD_DIAGNOSTICS = ("precision", "recall")

# The colophons' visual features, each "yes" or "no" ("maybe" too for `later_layer`).
FEATURES = (
    "script_change",
    "script_colour_change",
    "layout_change",
    "blank_space",
    "line_break",
    "later_layer",
    "highlight",
    "graphical_element",
    "erasure",
)

PAGE_KEYS = ("id", "file_name", "width", "height", "manuscript", "lines")
ANSWER_KEYS = ("width", "height", "manuscript", "colophons")

# Words that often open, close or date a colophon, as whole words of a line's folded text (see `fold`).
COLOPHON_WORDS = (
    "explicit",
    "expliciunt",
    "finit",
    "finis",
    "finitus",
    "anno domini",
    "amen",
    "deo gracias",
    "scripsit",
    "scriptus",
    "per manus",
)

# The transcription's abbreviation marks, as plain letters.
ABBREVIATIONS = str.maketrans(
    {"ſ": "s", "ꝑ": "p", "ꝓ": "p", "ꝗ": "q", "ꝙ": "q", "ꝛ": "r", "ꝰ": "us", "ꝯ": "con", "⁊": "et"}
)

Page = Mapping[str, Any]
Region = dict[str, Any]
Predictions = Mapping[str, Sequence[Mapping[str, Any]]]
Answers = Mapping[str, Mapping[str, Any]]


def load(folder: str | Path, split: str) -> list[dict[str, Any]]:
    """The split's pages from `<split>/metadata.jsonl`, in its order, each with `image_path`, its image's absolute
    path."""
    split_folder = Path(folder).resolve() / split
    pages = _read_jsonl(split_folder / "metadata.jsonl")
    for page in pages:
        if isinstance(page.get("file_name"), str):
            page["image_path"] = str(split_folder / page["file_name"])
    return pages


def answers(folder: str | Path, split: str = "dev", answers_file: str | Path | None = None) -> dict[str, dict]:
    """The answers by the pages' `id`: each page's `width`, `height`, `manuscript` and `colophons`.

    Train's and dev's come from their pages; test's from `answers_file`, which only the organisers have.
    """
    if answers_file is not None:
        records = _read_jsonl(Path(answers_file))
    elif split == "test":
        raise ValueError("Test's answers aren't in the task's folder: give the answers file.")
    else:
        records = load(folder, split)
    return {record["id"]: {key: record[key] for key in ANSWER_KEYS} for record in records}


def check_submission(predictions: Any, pages: Answers | Iterable[Page]) -> list[str]:
    """The submission's problems, as sentences; none when it can be scored.

    `pages`: the split's pages by `id` (as `answers` gives them), or its pages as `load` gives them; each needs its
    `width` and `height`. A page without predictions isn't a problem: its colophons count as missed. A page with more
    than `MAX_REGIONS` regions is one problem, its regions left unchecked.
    """
    if not isinstance(pages, Mapping):
        pages = {page["id"]: page for page in pages}
    if not isinstance(predictions, Mapping):
        return ["The submission isn't a mapping of the pages' ids to their regions."]
    problems = []
    for page_id, regions in predictions.items():
        if page_id not in pages:
            problems.append(f"Page {page_id!r} isn't one of the split's pages.")
            continue
        if not isinstance(regions, list):
            problems.append(f"Page {page_id}: its regions aren't a list.")
            continue
        if len(regions) > MAX_REGIONS:
            problems.append(f"Page {page_id}: {len(regions)} regions; at most {MAX_REGIONS} a page.")
            continue
        page = pages[page_id]
        for number, region in enumerate(regions, start=1):
            problem = _region_problem(region, page["width"], page["height"])
            if problem:
                problems.append(f"Page {page_id}, region {number}: {problem}.")
    return problems


def evaluate(predictions: Predictions, answers: Answers) -> Score:
    """The predictions' F1 at IoU 0.5 over all colophons, with diagnostics.

    The diagnostics: precision, recall and F1 at 0.5; F1 at 0.25 and 0.75; the mean IoU per colophon (its matched
    region's, 0 when missed); the counts; recall and F1 by manuscript; recall by each visual feature's value.
    Raises `ValueError` when `check_submission` finds problems.
    """
    problems = check_submission(predictions, answers)
    if problems:
        more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
        raise ValueError("The predictions can't be scored: " + " ".join(problems[:3]) + more)
    found: list[float] = []  # per colophon, its matched region's IoU, 0 when missed
    by_manuscript: dict[str, dict[str, Any]] = defaultdict(lambda: {"pages": 0, "predictions": 0, "ious": []})
    by_feature: dict[tuple[str, str], list[float]] = defaultdict(list)
    n_predictions = 0
    for page_id, page in answers.items():
        # Each region rasterised once, its overlaps with the others counted where their bounds meet.
        width, height = page["width"], page["height"]
        truths = [geometry.mask(colophon["regions"], width, height) for colophon in page["colophons"]]
        regions = [
            geometry.mask([geometry.region_to_polygon(region)], width, height)
            for region in predictions.get(page_id, [])
        ]
        ious = [[geometry.mask_iou(truth, region) for region in regions] for truth in truths]
        best = [0.0] * len(truths)
        for row, _, value in geometry.match(ious):
            best[row] = value
        found.extend(best)
        n_predictions += len(regions)
        manuscript = by_manuscript[page["manuscript"]]
        manuscript["pages"] += 1
        manuscript["predictions"] += len(regions)
        manuscript["ious"].extend(best)
        for colophon, value in zip(page["colophons"], best, strict=True):
            for feature, feature_value in colophon.get("features", {}).items():
                by_feature[feature, feature_value].append(value)

    counts = _counts(found, n_predictions, THRESHOLD)
    diagnostics: dict[str, Any] = {
        "f1": counts["f1"],
        "precision": counts["precision"],
        "recall": counts["recall"],
        **{f"f1_iou_{threshold}": _counts(found, n_predictions, threshold)["f1"] for threshold in OTHER_THRESHOLDS},
        "mean_iou": sum(found) / len(found) if found else 0.0,
        "pages": len(answers),
        "colophons": len(found),
        "predictions": n_predictions,
        "true_positives": counts["true_positives"],
        "false_positives": counts["false_positives"],
        "misses": counts["misses"],
        "by_manuscript": {name: _manuscript_counts(entry) for name, entry in sorted(by_manuscript.items())},
        "recall_by_feature": {
            feature: {
                value: {
                    "colophons": len(by_feature[feature, value]),
                    "recall": _counts(by_feature[feature, value], 0, THRESHOLD)["recall"],
                }
                for value in sorted(value for name, value in by_feature if name == feature)
            }
            for feature in _features(by_feature)
        },
    }
    return Score(value=counts["f1"], higher_is_better=True, diagnostics=diagnostics)


def summary(score: Score) -> str:
    """The headline and the main diagnostics, in three lines."""
    d = score.diagnostics
    return "\n".join(
        [
            f"{HEADLINE}: {score.value:.4f} (higher is better)",
            f"precision {d['precision']:.4f}, recall {d['recall']:.4f}; "
            f"F1 at IoU 0.25 {d['f1_iou_0.25']:.4f}, at 0.75 {d['f1_iou_0.75']:.4f}; mean IoU {d['mean_iou']:.4f}",
            f"{d['pages']} pages, {d['colophons']} colophons, {d['predictions']} regions: "
            f"{d['true_positives']} found, {d['false_positives']} false positives, {d['misses']} missed",
        ]
    )


def predict(pages: Iterable[Page], method: Callable[[Page], list[Region]]) -> dict[str, list[Region]]:
    """A method's regions for every page, in the submission format: `{id: [region, ...]}`."""
    return {page["id"]: method(page) for page in pages}


def last_lines(page: Page, n: int = 3) -> list[Region]:
    """The box around the page's last `n` lines in reading order: colophons tend to close a text."""
    lines = page["lines"][-n:] if n > 0 else []
    return [{"box": _box_around(lines)}] if lines else []


def keywords(page: Page) -> list[Region]:
    """A box around each run of consecutive lines whose folded text holds a colophon word (`COLOPHON_WORDS`); the
    last lines when no line does."""
    hits = [index for index, line in enumerate(page["lines"]) if has_colophon_word(line["text"])]
    if not hits:
        return last_lines(page)
    runs = [[hits[0]]]
    for index in hits[1:]:
        if index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return [{"box": _box_around([page["lines"][index] for index in run])} for run in runs]


BASELINES: dict[str, Callable[[Page], list[Region]]] = {"last-lines": last_lines, "keywords": keywords}


def fold(text: str) -> str:
    """The text in lower case, with the transcription's abbreviation marks as plain letters (`ſ` s, `ꝑ` p, `⁊` et,
    ...) and combining marks dropped."""
    decomposed = unicodedata.normalize("NFD", text.lower().translate(ABBREVIATIONS))
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def has_colophon_word(text: str) -> bool:
    """Whether the text, folded, holds one of `COLOPHON_WORDS` as whole words."""
    words = " " + " ".join(re.findall(r"\w+", fold(text))) + " "
    return any(f" {word} " in words for word in COLOPHON_WORDS)


def check_page(page: Page, split: str) -> list[str]:
    """The problems of one page's record and image, for the validator."""
    missing = [key for key in PAGE_KEYS if key not in page]
    if missing:
        return ["it has no " + ", ".join(f"`{key}`" for key in missing)]
    problems = []
    expected_file = f"images/{page['id']}.jpg"
    if page["file_name"] != expected_file:
        problems.append(f"its file_name is {page['file_name']!r}, not {expected_file!r}")
    image_path = Path(page["image_path"])
    if not image_path.is_file():
        problems.append("its image is missing")
    else:
        try:
            with Image.open(image_path) as image:
                size = image.size
        except OSError:
            problems.append("its image can't be read")
        else:
            if size != (page["width"], page["height"]):
                problems.append(
                    f"its image is {size[0]} × {size[1]} pixels, not {page['width']} × {page['height']} as its "
                    "record says"
                )
    if split == "test":
        if "colophons" in page:
            problems.append("it gives its colophons, which test's pages mustn't")
    elif not page.get("colophons"):
        problems.append("it has no colophons")
    else:
        problems.extend(_colophon_problems(page["colophons"], page["width"], page["height"]))
    return problems


def check_answers(answers: Answers, pages: Iterable[Page]) -> list[str]:
    """The problems of the test answers against the test pages they cover, for the validator."""
    sizes = {page["id"]: (page.get("width"), page.get("height")) for page in pages}
    problems = []
    for page_id, answer in answers.items():
        if page_id not in sizes:
            continue
        if (answer["width"], answer["height"]) != sizes[page_id]:
            problems.append(f"Page {page_id}: the answers give another size than its record.")
        if not answer["colophons"]:
            problems.append(f"Page {page_id}: the answers give it no colophons.")
        problems.extend(
            f"Page {page_id}: {problem}."
            for problem in _colophon_problems(answer["colophons"], answer["width"], answer["height"])
        )
    return problems


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _region_problem(region: Any, width: int, height: int) -> str | None:
    """What's wrong with a submitted region, or None."""
    if not isinstance(region, Mapping) or ("box" in region) == ("polygon" in region):
        return 'neither a box nor a polygon: give {"box": [x, y, w, h]} or {"polygon": [[x, y], ...]}'
    if "box" in region:
        box = region["box"]
        if not isinstance(box, list) or len(box) != 4 or not all(_is_number(value) for value in box):
            return "its box isn't four numbers [x, y, w, h]"
        if box[2] <= 0 or box[3] <= 0:
            return "a box of zero width or height"
    else:
        polygon = region["polygon"]
        if not isinstance(polygon, list) or not all(
            isinstance(point, list) and len(point) == 2 and all(_is_number(value) for value in point)
            for point in polygon
        ):
            return "its polygon isn't a list of [x, y] points"
        if len(polygon) < 3:
            return "a polygon of fewer than three points"
    if geometry.area([geometry.region_to_polygon(region)], width, height) == 0:
        return f"entirely outside its page ({width} × {height} pixels)"
    return None


def _colophon_problems(colophons: Sequence[Mapping[str, Any]], width: Any, height: Any) -> list[str]:
    problems = []
    for number, colophon in enumerate(colophons, start=1):
        regions = colophon.get("regions")
        if not isinstance(regions, list) or not regions:
            problems.append(f"colophon {number}: it has no regions")
        elif not all(isinstance(region, list) and len(region) >= 3 for region in regions):
            problems.append(f"colophon {number}: a region of its isn't a polygon of three points or more")
        elif not all(0 <= x <= width and 0 <= y <= height for region in regions for x, y in region):
            problems.append(f"colophon {number}: a region of its goes outside the page")
    return problems


def _counts(ious: Sequence[float], n_predictions: int, threshold: float) -> dict[str, Any]:
    true_positives = sum(1 for value in ious if value >= threshold)
    total = n_predictions + len(ious)
    return {
        "true_positives": true_positives,
        "false_positives": n_predictions - true_positives,
        "misses": len(ious) - true_positives,
        "precision": true_positives / n_predictions if n_predictions else 0.0,
        "recall": true_positives / len(ious) if ious else 0.0,
        "f1": 2 * true_positives / total if total else 0.0,
    }


def _manuscript_counts(entry: Mapping[str, Any]) -> dict[str, Any]:
    counts = _counts(entry["ious"], entry["predictions"], THRESHOLD)
    return {
        "pages": entry["pages"],
        "colophons": len(entry["ious"]),
        "predictions": entry["predictions"],
        "true_positives": counts["true_positives"],
        "recall": counts["recall"],
        "f1": counts["f1"],
    }


def _features(by_feature: Mapping[tuple[str, str], Any]) -> list[str]:
    """The features seen, those of `FEATURES` first, in its order."""
    seen = {feature for feature, _ in by_feature}
    return [feature for feature in FEATURES if feature in seen] + sorted(seen - set(FEATURES))


def _box_around(lines: Sequence[Mapping[str, Any]]) -> list[int | float]:
    points = [point for line in lines for point in (line.get("polygon") or line["baseline"])]
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    # At least one pixel wide and high, so that a line given by a flat baseline alone still makes a valid box.
    return [min(xs), min(ys), max(max(xs) - min(xs), 1), max(max(ys) - min(ys), 1)]
