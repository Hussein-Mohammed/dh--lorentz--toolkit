"""Boxes on a page: their overlap (IoU) and one-to-one matching; and points: whether one lies in a box or a polygon,
and how far from it.

A box `[x, y, w, h]` covers the page's pixels from its top left corner `(x, y)` to its bottom right `(x + w, y + h)`,
both included, the corners rounded half up and the box clipped to the page (`0 <= x < width`, `0 <= y < height`).
Overlaps are counted in whole pixels, so a score is the same on every machine. Points are compared with boxes and
polygons as they are given, edges included.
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


def in_box(point: Sequence[float], box: Sequence[float]) -> bool:
    """Whether the point lies inside the box `[x, y, w, h]` or on its edges."""
    px, py = point
    x, y, w, h = box
    return x <= px <= x + w and y <= py <= y + h


def distance_to_box(point: Sequence[float], box: Sequence[float]) -> float:
    """How far the point lies from the box `[x, y, w, h]`: 0 inside it or on its edges."""
    px, py = point
    x, y, w, h = box
    return math.hypot(max(x - px, 0, px - x - w), max(y - py, 0, py - y - h))


def in_polygon(point: Sequence[float], polygon: Sequence[Sequence[float]]) -> bool:
    """Whether the point lies inside the polygon (its points in order, the last joined to the first) or on its
    edges."""
    px, py = point
    inside = False
    for (x0, y0), (x1, y1) in _edges(polygon):
        on_line = (x1 - x0) * (py - y0) == (y1 - y0) * (px - x0)
        if on_line and min(x0, x1) <= px <= max(x0, x1) and min(y0, y1) <= py <= max(y0, y1):
            return True
        # An edge crossing the horizontal line through the point, to its right, flips inside and outside.
        if (y0 > py) != (y1 > py) and px < x0 + (py - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def distance_to_polygon(point: Sequence[float], polygon: Sequence[Sequence[float]]) -> float:
    """How far the point lies from the polygon: 0 inside it or on its edges; infinite for a polygon without points."""
    if in_polygon(point, polygon):
        return 0.0
    px, py = point
    return min(
        (_distance_to_segment(px, py, x0, y0, x1, y1) for (x0, y0), (x1, y1) in _edges(polygon)), default=math.inf
    )


def _edges(polygon: Sequence[Sequence[float]]) -> list[tuple[Sequence[float], Sequence[float]]]:
    return [(polygon[index], polygon[(index + 1) % len(polygon)]) for index in range(len(polygon))]


def _distance_to_segment(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    length = dx * dx + dy * dy
    share = 0.0 if length == 0 else min(max(((px - x0) * dx + (py - y0) * dy) / length, 0.0), 1.0)
    return math.hypot(px - x0 - share * dx, py - y0 - share * dy)


def _round(value: float) -> int:
    """Rounded half up, negative values too."""
    return math.floor(value + 0.5)


def _area(bounds: Bounds | None) -> int:
    if bounds is None:
        return 0
    return (bounds[2] - bounds[0] + 1) * (bounds[3] - bounds[1] + 1)
