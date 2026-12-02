"""What the tasks share in reading and checking their folders: JSON lines, the pages of a split with their images'
paths, numbers and boxes as submissions give them, and the pages' images."""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PIL import Image

from lorentz_toolkit import geometry


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """The records of a JSON lines file, in order."""
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def load(folder: str | Path, split: str, file: str = "metadata.jsonl") -> list[dict[str, Any]]:
    """The records of `<split>/<file>`, in order, each with `image_path`, its image's absolute path."""
    split_folder = Path(folder).resolve() / split
    records = read_jsonl(split_folder / file)
    for record in records:
        if isinstance(record.get("file_name"), str):
            record["image_path"] = str(split_folder / record["file_name"])
    return records


def is_number(value: Any) -> bool:
    """A finite number, not a boolean."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_box(box: Any) -> bool:
    """Four numbers, `[x, y, w, h]`."""
    return isinstance(box, list) and len(box) == 4 and all(is_number(value) for value in box)


def box_problem(box: Any, width: int, height: int) -> str | None:
    """What's wrong with a submitted box on a page of `width` by `height` pixels, or None."""
    if not is_box(box):
        return "its box isn't four numbers [x, y, w, h]"
    if box[2] <= 0 or box[3] <= 0:
        return "a box of zero width or height"
    if geometry.area(box, width, height) == 0:
        return f"entirely outside its page ({width} × {height} pixels)"
    return None


def inside(box: Any, width: Any, height: Any) -> bool:
    """Whether a box of the data, `[x, y, w, h]` with a positive width and height, lies on its page."""
    if not (is_box(box) and box[2] > 0 and box[3] > 0):
        return False
    x, y, w, h = box
    return 0 <= x <= width - w and 0 <= y <= height - h


def image_problems(page: Mapping[str, Any]) -> list[str]:
    """The problems of a page's image: missing, unreadable, or of another size than its record's `width` and
    `height`."""
    image_path = Path(page["image_path"])
    if not image_path.is_file():
        return ["its image is missing"]
    try:
        with Image.open(image_path) as image:
            size = image.size
    except OSError:
        return ["its image can't be read"]
    if size != (page["width"], page["height"]):
        return [f"its image is {size[0]} × {size[1]} pixels, not {page['width']} × {page['height']} as its record says"]
    return []


def missing_keys(record: Mapping[str, Any], keys: tuple[str, ...]) -> list[str]:
    """The problem of a record lacking some of `keys`, or none."""
    missing = [key for key in keys if key not in record]
    return ["it has no " + ", ".join(f"`{key}`" for key in missing)] if missing else []
