"""Boxes on a page: their overlap (IoU) and one-to-one matching.

A box `[x, y, w, h]` covers the page's pixels from its top left corner `(x, y)` to its bottom right `(x + w, y + h)`,
both included, the corners rounded half up and the box clipped to the page (`0 <= x < width`, `0 <= y < height`).
Overlaps are counted in whole pixels, so a score is the same on every machine.
"""

import math
from collections.abc import Sequence

Point = tuple[float, float]
Bounds = tuple[int, int, int, int]


def box_to_polygon(box: Sequence[float]) -> list[Point]:
    """The four corners of a box `[x, y, w, h]`, clockwise from the top left."""
    x, y, w, h = box
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def pixels(box: Sequence[float], width: int, height: int) -> Bounds | None:
    """The pixels a box covers on a page of `width` by `height` pixels, as inclusive bounds `(x0, y0, x1, y1)`; None
    when it covers none of the page."""
    x, y, w, h = box
    x0, y0 = max(_round(x), 0), max(_round(y), 0)
    x1, y1 = min(_round(x + w), width - 1), min(_round(y + h), height - 1)
    if x0 > x1 or y0 > y1:
        return None
    return x0, y0, x1, y1


def area(box: Sequence[float], width: int, height: int) -> int:
    """The number of the page's pixels a box covers."""
    return _area(pixels(box, width, height))


def iou(a: Sequence[float], b: Sequence[float], width: int, height: int) -> float:
    """The intersection over union of two boxes on a page of `width` by `height` pixels; 0 when both are empty."""
    bounds_a, bounds_b = pixels(a, width, height), pixels(b, width, height)
    shared = None
    if bounds_a is not None and bounds_b is not None:
        x0, y0 = max(bounds_a[0], bounds_b[0]), max(bounds_a[1], bounds_b[1])
        x1, y1 = min(bounds_a[2], bounds_b[2]), min(bounds_a[3], bounds_b[3])
        if x0 <= x1 and y0 <= y1:
            shared = (x0, y0, x1, y1)
    intersection = _area(shared)
    union = _area(bounds_a) + _area(bounds_b) - intersection
    return intersection / union if union else 0.0


def match(ious: Sequence[Sequence[float]]) -> list[tuple[int, int, float]]:
    """One-to-one pairs `(row, column, iou)` from a matrix of IoUs (rows: the truth, columns: the predictions).

    The pair with the highest IoU first, then the highest among the rows and columns left, while the IoU is above 0.
    Ties go to the lower row, then the lower column, so the result doesn't depend on the order of computation.
    """
    candidates = sorted((-value, row, column) for row, values in enumerate(ious) for column, value in enumerate(values))
    rows: set[int] = set()
    columns: set[int] = set()
    pairs = []
    for negative, row, column in candidates:
        if negative >= 0:
            break
        if row not in rows and column not in columns:
            rows.add(row)
            columns.add(column)
            pairs.append((row, column, -negative))
    return pairs


def _round(value: float) -> int:
    """Rounded half up, negative values too."""
    return math.floor(value + 0.5)


def _area(bounds: Bounds | None) -> int:
    if bounds is None:
        return 0
    return (bounds[2] - bounds[0] + 1) * (bounds[3] - bounds[1] + 1)
