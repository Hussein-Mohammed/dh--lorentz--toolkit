"""Find where texts begin, and identify them: for every page, a point where each text begins, linked to up to three
records of the task's inventory of texts.

A submission gives, by the pages' `id`, a list of points, `{"point": [x, y], "records": [id, ...]}`, in the page
image's pixels, the records best first. A point finds a beginning when it lies inside one of its boxes, inside or on
the polygon of one of its lines, or within 1% of the page's height of either. On each page, points and beginnings are
matched one to one: as many beginnings found as possible, and among those matchings, as many right links. A link is a
point's first record, right when it is one of the records of the beginning its point found. Two scores: the
beginnings' F1, and the links' F1.
"""

import json
import numbers
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import Any

from lorentz_toolkit import data, geometry
from lorentz_toolkit.tasks import Leaderboard, Score, leaderboard_lines
from lorentz_toolkit.text import has_word, words

NAME = "beginnings"
TITLE = "Find where texts begin, and identify them"
LEADERBOARDS = (
    Leaderboard(
        id="beginnings-identification",
        title="Beginnings — identification",
        metric="f1_point_in_region",
        score="value",
        label="F1",
        columns=(("precision", "Precision"), ("recall", "Recall")),
    ),
    Leaderboard(
        id="beginnings-linking",
        title="Beginnings — linking",
        metric="f1_top1",
        score="links_f1",
        label="F1",
        columns=(("links_precision", "Precision"), ("links_recall", "Recall"), ("links_recall_at_3", "Recall at 3")),
    ),
)

# At most this many points a page, and records a point: pages hold up to five beginnings.
MAX_POINTS = 20
MAX_RECORDS = 3
# A point within this share of the page's height of a beginning's boxes or lines finds it.
NEAR = 0.01

# All of them shown to participants: nothing by manuscript.
PUBLIC_DIAGNOSTICS = (
    "precision",
    "recall",
    "f1",
    "pages",
    "beginnings",
    "points",
    "found",
    "false_positives",
    "missed",
    "links_precision",
    "links_recall",
    "links_f1",
    "links_recall_at_3",
    "links_given",
    "right_links",
    "linked_beginnings",
)
# What the scoring service needs beside test's answers: the inventory, whose ids the links must name.
SCORING_FILES = {"inventory.jsonl": "inventory.jsonl"}

PAGE_KEYS = ("id", "file_name", "width", "height", "manuscript", "lines")
LINE_KEYS = ("text", "baseline", "polygon")
ANSWER_KEYS = ("width", "height", "manuscript", "lines", "beginnings")

# Words that often open a rubric, as whole words of a line's folded text (see `text.fold`).
RUBRIC_WORDS = (
    "incipit",
    "omelia",
    "homilia",
    "sermo",
    "lectio",
    "tractatus",
    "epistola",
    "prologus",
    "vita",
    "passio",
)

# The baseline `incipits`: the opening compared, in characters; the records shortlisted by the trigrams they share
# with it; and the similarity from which a line counts as opening a text, chosen on dev.
OPENING = 80
SHORTLIST = 100
SIMILARITY = 0.4

Page = Mapping[str, Any]
Point = dict[str, Any]
Predictions = Mapping[str, Sequence[Mapping[str, Any]]]


class Answers(dict):
    """The split's pages by `id`, each with its size, lines and beginnings; and the inventory's ids (`inventory`),
    which the links must name."""

    def __init__(self, pages: Mapping[str, Any], inventory: frozenset[int] | None = None) -> None:
        super().__init__(pages)
        self.inventory = inventory


def load(folder: str | Path, split: str) -> list[dict[str, Any]]:
    """The split's pages from `<split>/metadata.jsonl`, in its order, each with `image_path`, its image's absolute
    path."""
    return data.load(folder, split)


def inventory(folder: str | Path) -> list[dict[str, Any]]:
    """The inventory's records, `inventory.jsonl`: each with its `id`, `author`, `incipit`, `explicit`, codes and
    editions."""
    return data.read_jsonl(Path(folder) / "inventory.jsonl")


def answers(folder: str | Path | None, split: str = "dev", answers_file: str | Path | None = None) -> Answers:
    """The answers by the pages' `id`: each page's `width`, `height`, `manuscript`, `lines` and `beginnings`, with the
    inventory's ids.

    Train's and dev's come from their pages; test's from `answers_file`, which only the organisers have. The inventory
    comes from the folder, or, without one, from `inventory.jsonl` beside the answers file.
    """
    if answers_file is not None:
        pages = data.read_jsonl(answers_file)
    elif split == "test":
        raise ValueError("Test's answers aren't in the task's folder: give the answers file.")
    else:
        pages = load(folder, split)
    records = inventory(folder if folder is not None else Path(answers_file).parent)
    return Answers(
        {page["id"]: {key: page[key] for key in ANSWER_KEYS} for page in pages},
        frozenset(record["id"] for record in records),
    )


def check_submission(
    predictions: Any, pages: Mapping[str, Page] | Iterable[Page], inventory: Iterable[int] | None = None
) -> list[str]:
    """The submission's problems, as sentences; none when it can be scored.

    `pages`: the split's pages by `id` (as `answers` gives them), or its pages as `load` gives them; each needs its
    `width` and `height`. Records are checked against `inventory`, the inventory's ids, or those `answers` gives;
    without either, only as whole numbers. A page without predictions isn't a problem: its beginnings count as
    missed. A page with more than `MAX_POINTS` points is one problem, its points left unchecked.
    """
    if inventory is None:
        inventory = getattr(pages, "inventory", None)
    known = None if inventory is None else frozenset(inventory)
    if not isinstance(pages, Mapping):
        pages = {page["id"]: page for page in pages}
    if not isinstance(predictions, Mapping):
        return ["The submission isn't a mapping of the pages' ids to their points."]
    problems = []
    for page_id, points in predictions.items():
        if page_id not in pages:
            problems.append(f"Page {page_id!r} isn't one of the split's pages.")
            continue
        if not isinstance(points, list):
            problems.append(f"Page {page_id}: its points aren't a list.")
            continue
        if len(points) > MAX_POINTS:
            problems.append(f"Page {page_id}: {len(points)} points; at most {MAX_POINTS} a page.")
            continue
        page = pages[page_id]
        for number, point in enumerate(points, start=1):
            problems.extend(
                f"Page {page_id}, point {number}: {problem}."
                for problem in _point_problems(point, page["width"], page["height"], known)
            )
    return problems


def evaluate(predictions: Predictions, answers: Mapping[str, Page]) -> Score:
    """The predictions' F1 over all beginnings, and their links' F1, with diagnostics.

    On each page, points and beginnings are matched one to one: as many beginnings found as possible, then as many
    right links, then as many beginnings with a right record among their point's three. The diagnostics: precision,
    recall and F1 of the points; of the links, precision (over the points given with records), recall (over the
    beginnings whose text is in the inventory), F1 and recall at three; and the counts.
    Raises `ValueError` when `check_submission` finds problems.
    """
    problems = check_submission(predictions, answers)
    if problems:
        more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
        raise ValueError("The predictions can't be scored: " + " ".join(problems[:3]) + more)
    counts: Counter[str] = Counter()
    for page_id, page in answers.items():
        points = predictions.get(page_id, [])
        beginnings = page["beginnings"]
        near = NEAR * page["height"]
        finds = [
            [_finds(point["point"], beginning, page["lines"], near) for point in points] for beginning in beginnings
        ]
        given = [point.get("records") or [] for point in points]
        right = [[bool(ids) and ids[0] in beginning["records"] for ids in given] for beginning in beginnings]
        among = [[any(id_ in beginning["records"] for id_ in ids) for ids in given] for beginning in beginnings]
        pairs = match(finds, right, among)
        counts["beginnings"] += len(beginnings)
        counts["points"] += len(points)
        counts["found"] += len(pairs)
        counts["links_given"] += sum(1 for ids in given if ids)
        counts["right_links"] += sum(right[row][column] for row, column in pairs)
        counts["right_among_three"] += sum(among[row][column] for row, column in pairs)
        counts["linked_beginnings"] += sum(1 for beginning in beginnings if beginning["records"])

    found, points, beginnings = counts["found"], counts["points"], counts["beginnings"]
    right, given, linked = counts["right_links"], counts["links_given"], counts["linked_beginnings"]
    f1 = _share(2 * found, points + beginnings)
    diagnostics = {
        "precision": _share(found, points),
        "recall": _share(found, beginnings),
        "f1": f1,
        "pages": len(answers),
        "beginnings": beginnings,
        "points": points,
        "found": found,
        "false_positives": points - found,
        "missed": beginnings - found,
        "links_precision": _share(right, given),
        "links_recall": _share(right, linked),
        "links_f1": _share(2 * right, given + linked),
        "links_recall_at_3": _share(counts["right_among_three"], linked),
        "links_given": given,
        "right_links": right,
        "linked_beginnings": linked,
    }
    return Score(value=f1, higher_is_better=True, diagnostics=diagnostics)


def match(
    finds: Sequence[Sequence[bool]], right: Sequence[Sequence[bool]], among: Sequence[Sequence[bool]]
) -> list[tuple[int, int]]:
    """One-to-one pairs `(beginning, point)` among those where the point finds the beginning (`finds[beginning]
    [point]`): the most beginnings found; among those matchings, the most right links (`right`); among those, the
    most right records among a point's three (`among`).

    Exact, by dynamic programming over the points in order, a state per set of beginnings found: a page holds a few
    beginnings. Of equally good matchings, the first found is kept, so the result doesn't vary.
    """
    rows = len(finds)
    columns = len(finds[0]) if rows else 0
    # For each set of beginnings found (a bit mask), the best counts so far and the pairs giving them.
    best: dict[int, tuple[tuple[int, int, int], tuple[tuple[int, int], ...]]] = {0: ((0, 0, 0), ())}
    for column in range(columns):
        following = dict(best)
        for found, (value, pairs) in best.items():
            for row in range(rows):
                if found >> row & 1 or not finds[row][column]:
                    continue
                key = found | 1 << row
                better = (value[0] + 1, value[1] + right[row][column], value[2] + among[row][column])
                if key not in following or better > following[key][0]:
                    following[key] = (better, (*pairs, (row, column)))
        best = following
    return list(max(best.values(), key=lambda entry: entry[0])[1])


def summary(score: Score) -> str:
    """Each leaderboard's score and the main diagnostics, in four lines."""
    d = score.diagnostics
    return "\n".join(
        [
            *leaderboard_lines(LEADERBOARDS, score),
            f"points: precision {d['precision']:.4f}, recall {d['recall']:.4f}; links: precision "
            f"{d['links_precision']:.4f}, recall {d['links_recall']:.4f}, recall at 3 {d['links_recall_at_3']:.4f}",
            f"{d['pages']} pages, {d['beginnings']} beginnings, {d['points']} points: {d['found']} found, "
            f"{d['false_positives']} false positives, {d['missed']} missed; {d['links_given']} links given, "
            f"{d['right_links']} right, of {d['linked_beginnings']} beginnings whose text is in the inventory",
        ]
    )


def predict(pages: Iterable[Page], method: Callable[[Page], list[Point]]) -> dict[str, list[Point]]:
    """A method's points for every page, in the submission format: `{id: [{"point": [x, y], "records": [...]},
    ...]}`."""
    return {page["id"]: method(page) for page in pages}


def line_start(line: Mapping[str, Any]) -> list[float]:
    """Where a line starts: the first point of its baseline, which lies inside the line's polygon."""
    return list(line["baseline"][0])


def has_rubric_word(text: str) -> bool:
    """Whether the text, folded, holds one of `RUBRIC_WORDS` as whole words."""
    return has_word(text, RUBRIC_WORDS)


def rubrics(page: Page) -> list[Point]:
    """A point at the start of each run of consecutive lines holding a rubric's word (`RUBRIC_WORDS`), without
    records."""
    hits = [index for index, line in enumerate(page["lines"]) if has_rubric_word(line["text"])]
    return [{"point": line_start(page["lines"][run[0]]), "records": []} for run in _runs(hits)]


class Incipits:
    """The baseline `incipits`: a point where a line, read with the next, opens as one of the inventory's incipits
    does, linked to the three records it's most like.

    Texts are compared by their character trigrams, once folded (see `text.fold`), with `v` as `u` and `j` as `i`, as
    the inventory writes them: the first `OPENING` characters of a line and the next against each record's incipit.
    The records sharing the most trigrams with it are shortlisted, and ranked by Dice's similarity (twice the
    trigrams shared over the trigrams of both). A line opens a text when its best record's similarity reaches
    `threshold`; of consecutive such lines, the most similar, and no more than `MAX_POINTS` a page. Its point goes at
    the line's start, or at the line above's when that one holds a rubric's word.
    """

    def __init__(self, records: Iterable[Mapping[str, Any]], threshold: float = SIMILARITY) -> None:
        self.threshold = threshold
        self.ids: list[int] = []
        self.trigrams: list[frozenset[str]] = []
        self.index: dict[str, list[int]] = {}
        for record in records:
            trigrams = _trigrams(_normalize(record.get("incipit") or ""))
            for trigram in trigrams:
                self.index.setdefault(trigram, []).append(len(self.ids))
            self.ids.append(record["id"])
            self.trigrams.append(trigrams)

    def nearest(self, text: str, n: int = 3) -> list[tuple[float, int]]:
        """The `n` records whose incipits the text's opening is most like, best first: `(similarity, id)`."""
        trigrams = _trigrams(_normalize(text))
        if not trigrams:
            return []
        shared = Counter(chain.from_iterable(self.index.get(trigram, ()) for trigram in trigrams))
        ranked = sorted(
            ((2 * count / (len(trigrams) + len(self.trigrams[k])), -k) for k, count in shared.most_common(SHORTLIST)),
            reverse=True,
        )
        return [(similarity, self.ids[-k]) for similarity, k in ranked[:n]]

    def __call__(self, page: Page) -> list[Point]:
        lines = page["lines"]
        best = []
        for index, line in enumerate(lines):
            following = lines[index + 1]["text"] if index + 1 < len(lines) else ""
            best.append(self.nearest(f"{line['text']} {following}"))
        opening = [index for index, nearest in enumerate(best) if nearest and nearest[0][0] >= self.threshold]
        chosen = [max(run, key=lambda line: best[line][0][0]) for run in _runs(opening)]
        # No more than a page takes: the most similar, in the page's order.
        chosen = sorted(sorted(chosen, key=lambda line: -best[line][0][0])[:MAX_POINTS])
        points = []
        for index in chosen:
            start = index - 1 if index > 0 and has_rubric_word(lines[index - 1]["text"]) else index
            points.append({"point": line_start(lines[start]), "records": [id_ for _, id_ in best[index]]})
        return points


def baselines(folder: str | Path) -> dict[str, Callable[[Page], list[Point]]]:
    """The baselines by name: `rubrics`, and `incipits`, which reads the folder's inventory."""
    return {"rubrics": rubrics, "incipits": Incipits(inventory(folder))}


def check_page(page: Page, split: str) -> list[str]:
    """The problems of one page's record and image, for the validator."""
    missing = data.missing_keys(page, PAGE_KEYS)
    if missing:
        return missing
    problems = []
    expected_file = f"images/{page['id']}.jpg"
    if page["file_name"] != expected_file:
        problems.append(f"its file_name is {page['file_name']!r}, not {expected_file!r}")
    problems.extend(data.image_problems(page))
    lines = page["lines"]
    if not isinstance(lines, list) or not all(
        isinstance(line, Mapping) and set(LINE_KEYS) <= set(line) for line in lines
    ):
        return [*problems, "a line of its lacks its text, baseline or polygon"]
    if split == "test":
        if "beginnings" in page:
            problems.append("it gives its beginnings, which test's pages mustn't")
    elif not isinstance(page.get("beginnings"), list):
        problems.append("it has no beginnings")
    else:
        problems.extend(_beginning_problems(page["beginnings"], page["width"], page["height"], len(lines)))
    return problems


def check_answers(answers: Mapping[str, Page], pages: Iterable[Page]) -> list[str]:
    """The problems of the test answers against the test pages they cover, for the validator."""
    sizes = {page["id"]: (page.get("width"), page.get("height")) for page in pages}
    known = getattr(answers, "inventory", None)
    problems = []
    for page_id, answer in answers.items():
        if page_id not in sizes:
            continue
        if (answer["width"], answer["height"]) != sizes[page_id]:
            problems.append(f"Page {page_id}: the answers give another size than its record.")
        found = _beginning_problems(answer["beginnings"], answer["width"], answer["height"], len(answer["lines"]))
        problems.extend(f"Page {page_id}: {problem}." for problem in found)
        if known is not None:
            unknown = sorted({id_ for beginning in answer["beginnings"] for id_ in beginning["records"]} - known)
            if unknown:
                problems.append(f"Page {page_id}: records not in the inventory: {', '.join(map(str, unknown))}.")
    return problems


def check_folder(folder: str | Path) -> list[str]:
    """The inventory's problems, and those of the records the splits and the sample submission name: the inventory's
    ids unique whole numbers, and every record train and dev give, and the sample submission's, in it."""
    try:
        records = inventory(folder)
    except (OSError, ValueError) as error:
        return [f"inventory.jsonl can't be read ({error})."]
    ids = [record.get("id") for record in records]
    problems = []
    if not all(_is_id(id_) for id_ in ids):
        problems.append("inventory.jsonl: a record's id isn't a whole number.")
    repeated = sorted(id_ for id_, count in Counter(ids).items() if count > 1 and _is_id(id_))
    if repeated:
        problems.append(f"inventory.jsonl: {len(repeated)} ids are given twice or more: {_some(repeated)}.")
    known = frozenset(ids)
    for split in ("train", "dev"):
        try:
            pages = load(folder, split)
        except (OSError, ValueError):
            continue  # the validator says so
        named = {id_ for page in pages for beginning in page.get("beginnings") or [] for id_ in beginning["records"]}
        unknown = sorted(id_ for id_ in named - known if _is_id(id_))
        if unknown:
            problems.append(f"{split}: {len(unknown)} records aren't in the inventory: {_some(unknown)}.")
    try:
        sample = json.loads((Path(folder) / "sample_submission.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return problems  # the validator says so
    points = chain.from_iterable(value for value in sample.values() if isinstance(value, list))
    named = {id_ for point in points if isinstance(point, Mapping) for id_ in _records(point) if _is_id(id_)}
    unknown = sorted(named - known)
    if unknown:
        problems.append(f"sample_submission.json: {len(unknown)} records aren't in the inventory: {_some(unknown)}.")
    return problems


def _point_problems(entry: Any, width: int, height: int, known: frozenset[int] | None) -> list[str]:
    """What's wrong with a submitted point and its records."""
    if not isinstance(entry, Mapping) or "point" not in entry:
        return ['not a point: give {"point": [x, y], "records": [id, ...]}']
    problems = []
    point = entry["point"]
    if not (isinstance(point, list) and len(point) == 2 and all(data.is_number(value) for value in point)):
        problems.append("its point isn't two numbers [x, y]")
    elif not (0 <= point[0] <= width and 0 <= point[1] <= height):
        problems.append(f"its point is outside the page ({width} × {height} pixels)")
    records = entry.get("records")
    if records is None:
        return problems
    if not isinstance(records, list):
        return [*problems, "its records aren't a list of the inventory's ids"]
    if len(records) > MAX_RECORDS:
        return [*problems, f"{len(records)} records; at most {MAX_RECORDS} a point"]
    for value in records:
        if isinstance(value, str) and value.strip().isdigit():
            problems.append(f'give the number {int(value)}, not the text "{value}"')
        elif not _is_id(value):
            problems.append(f"its record {json.dumps(value, default=str)} isn't an inventory id, a whole number")
        elif known is not None and value not in known:
            problems.append(f"its record {value} isn't in the inventory")
    return problems


def _beginning_problems(beginnings: Any, width: Any, height: Any, n_lines: int) -> list[str]:
    if not isinstance(beginnings, list):
        return ["its beginnings aren't a list"]
    problems = []
    for number, beginning in enumerate(beginnings, start=1):
        if not isinstance(beginning, Mapping) or not {"boxes", "lines", "records"} <= set(beginning):
            problems.append(f"beginning {number}: it lacks its boxes, lines or records")
            continue
        boxes, lines, records = beginning["boxes"], beginning["lines"], beginning["records"]
        if not isinstance(boxes, list) or not boxes:
            problems.append(f"beginning {number}: it has no boxes")
        elif not all(data.inside(box, width, height) for box in boxes):
            problems.append(f"beginning {number}: a box of its isn't [x, y, w, h] inside the page")
        if not isinstance(lines, list) or not all(_is_id(index) and 0 <= index < n_lines for index in lines):
            problems.append(f"beginning {number}: its lines aren't positions in the page's lines")
        if not isinstance(records, list) or not all(_is_id(id_) for id_ in records):
            problems.append(f"beginning {number}: its records aren't the inventory's ids")
    return problems


def _finds(
    point: Sequence[float], beginning: Mapping[str, Any], lines: Sequence[Mapping[str, Any]], near: float
) -> bool:
    """Whether the point finds the beginning: in one of its boxes or its lines' polygons, or within `near` of one."""
    distances = chain(
        (geometry.distance_to_box(point, box) for box in beginning["boxes"]),
        (geometry.distance_to_polygon(point, lines[index]["polygon"]) for index in beginning["lines"]),
    )
    return any(distance <= near for distance in distances)


def _records(point: Mapping[str, Any]) -> list[Any]:
    records = point.get("records")
    return records if isinstance(records, list) else []


def _is_id(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _runs(indices: Sequence[int]) -> list[list[int]]:
    """Consecutive indices grouped: [1, 2, 4] gives [[1, 2], [4]]."""
    runs: list[list[int]] = []
    for index in indices:
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def _normalize(text: str) -> str:
    return words(text).replace("v", "u").replace("j", "i")[:OPENING]


def _trigrams(text: str) -> frozenset[str]:
    padded = f" {text} " if text else ""
    return frozenset(padded[index : index + 3] for index in range(len(padded) - 2))


def _some(values: Sequence[Any], limit: int = 5) -> str:
    return ", ".join(map(str, values[:limit])) + (", …" if len(values) > limit else "")
