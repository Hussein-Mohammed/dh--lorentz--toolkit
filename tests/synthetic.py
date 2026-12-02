"""A small synthetic colophon task: six white pages of ten made-up lines, in the task folder's format."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from lorentz_toolkit.tasks.colophons import FEATURES

WIDTH, HEIGHT = 100, 200

# Lines 8 and 9 hold colophon words; "tamen" mustn't count as "amen".
TEXTS = (
    "lorem ipsum dolor",
    "sit amet tamen",
    "consectetur adipiscing",
    "sed do eiusmod",
    "tempor incididunt",
    "ut labore",
    "et dolore",
    "magna aliqua",
    "Ex̾plicit liber",
    "finitus est",
)


@dataclass
class Task:
    folder: Path
    answers_file: Path


def line(index: int, text: str) -> dict[str, Any]:
    top = 10 + 18 * index
    return {
        "text": text,
        "baseline": [[10, top + 10], [90, top + 10]],
        "polygon": [[10, top], [90, top], [90, top + 12], [10, top + 12]],
        "confidence": 0.9,
    }


def lines_box(first: int, last: int) -> list[int]:
    """The box around lines `first` to `last`, as the baselines draw it."""
    top, bottom = 10 + 18 * first, 10 + 18 * last + 12
    return [10, top, 80, bottom - top]


def colophon(first: int, last: int, **features: str) -> dict[str, Any]:
    return {
        "languages": ["lat"],
        "text": "Explicit liber.",
        "features": {**{feature: "no" for feature in FEATURES}, **features},
        "boxes": [lines_box(first, last)],
        "lines": list(range(first, last + 1)),
        "lines_text": "\n".join(TEXTS[first : last + 1]),
    }


def page(page_id: str, manuscript: str, colophons: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": page_id,
        "file_name": f"images/{page_id}.jpg",
        "width": WIDTH,
        "height": HEIGHT,
        "manuscript": manuscript,
        "lines": [line(index, text) for index, text in enumerate(TEXTS)],
    }
    if colophons is not None:
        record["colophons"] = colophons
    return record


def make_task(root: Path) -> Task:
    """The task in `root/colophons`, its test answers in `root/answers/colophons/test.jsonl`."""
    folder = root / "colophons"
    splits = {
        "train": [
            page("0001", "m0001", [colophon(8, 9, blank_space="yes")]),
            page("0002", "m0001", [colophon(8, 9)]),
        ],
        "dev": [
            page("0003", "m0002", [colophon(8, 9, blank_space="yes")]),
            page("0004", "m0003", [colophon(6, 9, later_layer="maybe")]),
        ],
        "test": [page("0005", "m0004"), page("0006", "m0004")],
    }
    for split, pages in splits.items():
        write_jsonl(folder / split / "metadata.jsonl", pages)
        (folder / split / "images").mkdir()
        for record in pages:
            Image.new("RGB", (WIDTH, HEIGHT), "white").save(folder / split / record["file_name"], "JPEG")
    test_colophons = {"0005": [colophon(8, 9)], "0006": [colophon(8, 9), colophon(0, 1, script_change="yes")]}
    answers_file = root / "answers" / "colophons" / "test.jsonl"
    write_jsonl(
        answers_file,
        [
            {
                **{key: record[key] for key in ("id", "width", "height", "manuscript")},
                "page_id": f"page-{record['id']}",
                "shelfmark": "Shelfmark 1",
                "colophons": [{**c, "heurist_id": 1, "locus": "1r"} for c in test_colophons[record["id"]]],
            }
            for record in splits["test"]
        ],
    )
    write_json(
        folder / "task.json",
        {
            "name": "colophons",
            "title": "Find the colophons",
            "version": "2026-01-01",
            "metric": "f1_iou_0.5",
            "higher_is_better": True,
            "splits": {split: len(pages) for split, pages in splits.items()},
        },
    )
    write_json(
        folder / "sample_submission.json",
        {record["id"]: [{"box": [0, HEIGHT * 3 // 4, WIDTH, HEIGHT // 4]}] for record in splits["test"]},
    )
    (folder / "README.md").write_text("# Find the colophons\n", encoding="utf-8")
    (folder / "checksums.tsv").write_text("path\tbytes\tsha256\n", encoding="utf-8")
    return Task(folder=folder, answers_file=answers_file)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def edit_pages(path: Path, edit: Callable[[list[dict[str, Any]]], None]) -> None:
    """Rewrites a JSON lines file after `edit` changes its records in place."""
    records = read_jsonl(path)
    edit(records)
    write_jsonl(path, records)


# The beginnings: pages of ten lines on which texts begin, an inventory of three texts.

INVENTORY = [
    {"id": 101, "author": "Augustinus", "incipit": "Legimus in evangelio fratres karissimi quod salvator"},
    {"id": 102, "author": "Beda", "incipit": "In principio erat verbum et verbum erat apud deum"},
    {"id": 103, "author": "Hieronymus", "incipit": "Beatus vir qui non abiit in consilio impiorum"},
]
# A rubric on line 0, the text it announces on lines 1 and 2; another text on lines 5 and 6.
BEGINNING_TEXTS = (
    "Incipit ſermo de pace",
    "Legimus in euangelio fr̃s",
    "karissimi quod saluator",
    "lorem ipsum dolor",
    "sit amet consectetur",
    "In principio erat uerbum",
    "et uerbum erat apud deum",
    "magna aliqua",
    "ut enim ad minim",
    "quis nostrud",
)


def beginning(first: int, last: int, records: list[int]) -> dict[str, Any]:
    return {
        "boxes": [lines_box(first, last)],
        "lines": list(range(first, last + 1)),
        "lines_text": "\n".join(BEGINNING_TEXTS[first : last + 1]),
        "records": records,
        "catalogue_record": None,
    }


def beginnings_page(page_id: str, manuscript: str, beginnings: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": page_id,
        "file_name": f"images/{page_id}.jpg",
        "width": WIDTH,
        "height": HEIGHT,
        "manuscript": manuscript,
        "lines": [line(index, text) for index, text in enumerate(BEGINNING_TEXTS)],
    }
    if beginnings is not None:
        record["beginnings"] = beginnings
    return record


def make_beginnings(root: Path) -> Task:
    """The task in `root/beginnings`, its test answers in `root/answers/beginnings/test.jsonl`."""
    folder = root / "beginnings"
    splits = {
        "train": [beginnings_page("0001", "m0001", [beginning(0, 2, [101]), beginning(5, 6, [102])])],
        "dev": [
            beginnings_page("0002", "m0002", [beginning(0, 2, [101]), beginning(5, 6, [102, 103])]),
            beginnings_page("0003", "m0002", []),
        ],
        "test": [beginnings_page("0004", "m0003"), beginnings_page("0005", "m0003")],
    }
    for split, pages in splits.items():
        write_jsonl(folder / split / "metadata.jsonl", pages)
        (folder / split / "images").mkdir()
        for record in pages:
            Image.new("RGB", (WIDTH, HEIGHT), "white").save(folder / split / record["file_name"], "JPEG")
    test_beginnings = {"0004": [beginning(0, 2, [101]), beginning(5, 6, [])], "0005": [beginning(5, 6, [102])]}
    answers_file = root / "answers" / "beginnings" / "test.jsonl"
    write_jsonl(answers_file, [{**record, "beginnings": test_beginnings[record["id"]]} for record in splits["test"]])
    write_jsonl(folder / "inventory.jsonl", INVENTORY)
    write_json(
        folder / "task.json",
        {
            "name": "beginnings",
            "title": "Find where texts begin, and identify them",
            "version": "2026-01-01",
            "metrics": {"beginnings": "f1_point_in_region", "links": "f1_top1"},
            "higher_is_better": True,
            "splits": {split: len(pages) for split, pages in splits.items()},
        },
    )
    write_json(
        folder / "sample_submission.json",
        {record["id"]: [{"point": [10, 20], "records": [101]}] for record in splits["test"]},
    )
    (folder / "README.md").write_text("# Find where texts begin, and identify them\n", encoding="utf-8")
    (folder / "checksums.tsv").write_text("path\tbytes\tsha256\n", encoding="utf-8")
    return Task(folder=folder, answers_file=answers_file)


# The decorations: items described, each on a page of its manuscript.


def decoration_page(manuscript: str, place: int) -> dict[str, Any]:
    return {
        "id": f"{manuscript}-{place:04}",
        "file_name": f"images/{manuscript}/{place:04}.jpg",
        "manuscript": manuscript,
        "width": WIDTH,
        "height": HEIGHT,
    }


def item(item_id: str, manuscript: str, photos: int = 0, **answer: Any) -> dict[str, Any]:
    return {
        "id": item_id,
        "manuscript": manuscript,
        "description": {
            "title": {"nl": "Annunciatie", "en": "Annunciation"},
            "iconclass": [{"code": "73A5", "label": "annunciation"}],
            "kind": [{"nl": "miniatuur", "en": "miniature"}],
            "date": "ca. 1475-1500",
            "dimensions": {"height": 80, "width": 60},
            "text": "Hours of the Virgin",
            "artist": "Anoniem",
        },
        "context": {"title": "Getijdenboek", "codicology": "", "decoration": ""},
        "rkd_photos": [f"rkd_photos/{item_id}-{number}.jpg" for number in range(1, photos + 1)],
        **answer,
    }


def make_decorations(root: Path) -> Task:
    """The task in `root/decorations`, its test answers in `root/answers/decorations/test.jsonl`: dev's manuscripts
    m0001 (three pages) and m0002 (two), test's m0003 (four) and m0004 (one)."""
    folder = root / "decorations"
    pages = {
        "dev": [decoration_page("m0001", place) for place in (1, 2, 3)]
        + [decoration_page("m0002", 1), decoration_page("m0002", 2)],
        "test": [decoration_page("m0003", place) for place in (1, 2, 3, 4)] + [decoration_page("m0004", 1)],
    }
    items = {
        "dev": [
            item("0001", "m0001", photos=1, page="m0001-0002", box=[10, 20, 50, 60], source={"shelfmark": "Ms. 1"}),
            item("0002", "m0002", page="m0002-0001", box=[0, 0, 100, 200], source={"shelfmark": "Ms. 2"}),
        ],
        "test": [item("0003", "m0003", photos=1), item("0004", "m0003"), item("0005", "m0004")],
    }
    test_answers = {
        "0003": ("m0003-0002", [10, 20, 50, 60]),
        "0004": ("m0003-0004", [0, 100, 100, 100]),
        "0005": ("m0004-0001", [20, 20, 40, 40]),
    }
    for split in ("dev", "test"):
        write_jsonl(folder / split / "metadata.jsonl", pages[split])
        write_jsonl(folder / split / "items.jsonl", items[split])
        for record in pages[split]:
            (folder / split / record["file_name"]).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (WIDTH, HEIGHT), "white").save(folder / split / record["file_name"], "JPEG")
        for record in items[split]:
            for photo in record["rkd_photos"]:
                (folder / split / photo).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (40, 30), "white").save(folder / split / photo, "JPEG")
    train = [
        {
            "id": "KB:1",
            "file_name": "images/kb-1.jpg",
            "page_file_name": "images/kb-1-page.jpg",
            "description": {},
            "manuscript": "KW 1",
            "source": "KB",
        },
        {
            "id": "RKD:2-1",
            "file_name": "images/rkd-2-1.jpg",
            "page_file_name": None,
            "description": {},
            "manuscript": "https://rkd.nl/2",
            "source": "RKD",
        },
    ]
    write_jsonl(folder / "train" / "metadata.jsonl", train)
    (folder / "train" / "images").mkdir()
    for name in ("kb-1.jpg", "kb-1-page.jpg", "rkd-2-1.jpg"):
        Image.new("RGB", (30, 40), "white").save(folder / "train" / "images" / name, "JPEG")
    answers_file = root / "answers" / "decorations" / "test.jsonl"
    write_jsonl(
        answers_file,
        [
            {"id": item_id, "manuscript": page[:5], "page": page, "box": box, "width": WIDTH, "height": HEIGHT}
            for item_id, (page, box) in test_answers.items()
        ],
    )
    write_json(
        folder / "task.json",
        {
            "name": "decorations",
            "title": "Find the described decorations",
            "version": "2026-01-01",
            "metric": "page_accuracy",
            "metrics": ["page_accuracy", "region_accuracy"],
            "higher_is_better": True,
            "splits": {"train": len(train), "dev": len(items["dev"]), "test": len(items["test"])},
        },
    )
    write_json(
        folder / "sample_submission.json",
        {record["id"]: {"page": f"{record['manuscript']}-0001", "box": [10, 20, 80, 160]} for record in items["test"]},
    )
    (folder / "README.md").write_text("# Find the described decorations\n", encoding="utf-8")
    (folder / "checksums.tsv").write_text("path\tbytes\tsha256\n", encoding="utf-8")
    return Task(folder=folder, answers_file=answers_file)
