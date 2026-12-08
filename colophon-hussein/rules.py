"""Simple rules: box the last run of colophon-word lines plus 3 lines, else the last 3 lines."""

import math
import statistics
from typing import Any

from lorentz_toolkit.tasks import colophons

MIN_CHARACTERS = 6  # shorter lines are junk
MIN_WIDTH_SHARE = 0.2  # narrower lines (share of the median width) are junk
LINES = 3  # lines added after the run, or taken at the end of the page


def find(page: dict[str, Any]) -> list[dict[str, Any]]:
    """The page's colophon box, `[{"box": [x, y, w, h]}]`."""
    lines = kept_lines(page)
    if not lines:
        return []
    run = last_colophon_word_run(lines)
    if run is None:
        chosen = lines[-LINES:]
    else:
        first, last = run
        chosen = lines[first : last + 1 + LINES]
    return [{"box": box_around(chosen, page["width"], page["height"])}]


def kept_lines(page: dict[str, Any]) -> list[dict[str, Any]]:
    """The page's lines without junk lines (all of them if every line is junk)."""
    lines = page["lines"]
    if not lines:
        return []
    widths = [line_width(line) for line in lines]
    median_width = statistics.median(widths)
    kept = [
        line
        for line, width in zip(lines, widths, strict=True)
        if len(line["text"].strip()) >= MIN_CHARACTERS and width >= MIN_WIDTH_SHARE * median_width
    ]
    return kept or list(lines)


def last_colophon_word_run(lines: list[dict[str, Any]]) -> tuple[int, int] | None:
    """First and last index of the last run of consecutive lines with a colophon word, or None."""
    hits = [position for position, line in enumerate(lines) if colophons.has_colophon_word(line["text"])]
    if not hits:
        return None
    last = first = hits[-1]
    while first - 1 in hits:
        first -= 1
    return first, last


def box_around(lines: list[dict[str, Any]], width: int, height: int) -> list[int]:
    """The tight box `[x, y, w, h]` around the lines' polygons, in whole pixels inside the page."""
    bounds = [line_bounds(line) for line in lines]
    left = min(max(math.floor(min(b[0] for b in bounds)), 0), width - 1)
    top = min(max(math.floor(min(b[1] for b in bounds)), 0), height - 1)
    right = min(math.ceil(max(b[2] for b in bounds)), width)
    bottom = min(math.ceil(max(b[3] for b in bounds)), height)
    return [left, top, max(right - left, 1), max(bottom - top, 1)]


def line_bounds(line: dict[str, Any]) -> tuple[float, float, float, float]:
    """The line's `(left, top, right, bottom)`, from its polygon or else its baseline."""
    points = line.get("polygon") or line["baseline"]
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    return min(xs), min(ys), max(xs), max(ys)


def line_width(line: dict[str, Any]) -> float:
    """The line's width in pixels."""
    left, _, right, _ = line_bounds(line)
    return right - left
