"""Regions on a page: polygons and boxes, their overlap (IoU) and one-to-one matching.

Regions are compared as the page's pixels they cover: each polygon is rasterised, its outline included, and clipped
to the page (`0 <= x < width`, `0 <= y < height`). A box `[x, y, w, h]` is the polygon of its four corners. A region
in several parts (a colophon running over columns) is a list of polygons, compared as their union.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image, ImageChops, ImageDraw

Point = tuple[float, float]
Polygon = list[Point]
Polygons = Sequence[Sequence[Sequence[float]]]
Bounds = tuple[int, int, int, int]


def box_to_polygon(box: Sequence[float]) -> Polygon:
    """The four corners of a box `[x, y, w, h]`, clockwise from the top left."""
    x, y, w, h = box
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def region_to_polygon(region: Mapping[str, Any]) -> Polygon:
    """A region given as `{"box": [x, y, w, h]}` or `{"polygon": [[x, y], ...]}`, as a polygon."""
    if "box" in region:
        return box_to_polygon(region["box"])
    return [(x, y) for x, y in region["polygon"]]


def area(polygons: Polygons, width: int, height: int) -> int:
    """The number of the page's pixels the polygons cover together."""
    points = _pixels(polygons)
    bounds = _clip(_bounds(points), width, height)
    if bounds is None:
        return 0
    return _count(_mask(points, bounds))


def iou(a: Polygons, b: Polygons, width: int, height: int) -> float:
    """The intersection over union of two regions, each a list of polygons, on a page of `width` by `height` pixels;
    0 when both are empty."""
    points_a, points_b = _pixels(a), _pixels(b)
    bounds_a, bounds_b = _bounds(points_a), _bounds(points_b)
    if bounds_a is None or bounds_b is None or not _overlap(bounds_a, bounds_b):
        return 0.0
    # Rasterised on the two regions' bounding box only, not the whole page.
    union_bounds = (
        min(bounds_a[0], bounds_b[0]),
        min(bounds_a[1], bounds_b[1]),
        max(bounds_a[2], bounds_b[2]),
        max(bounds_a[3], bounds_b[3]),
    )
    bounds = _clip(union_bounds, width, height)
    if bounds is None:
        return 0.0
    mask_a, mask_b = _mask(points_a, bounds), _mask(points_b, bounds)
    intersection = _count(ImageChops.logical_and(mask_a, mask_b))
    union = _count(mask_a) + _count(mask_b) - intersection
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


def _pixels(polygons: Polygons) -> list[list[tuple[int, int]]]:
    # Rounded half up here rather than by Pillow, whose handling of fractions isn't documented.
    return [[(math.floor(x + 0.5), math.floor(y + 0.5)) for x, y in polygon] for polygon in polygons]


def _bounds(polygons: Sequence[Sequence[tuple[int, int]]]) -> Bounds | None:
    xs = [x for polygon in polygons for x, _ in polygon]
    ys = [y for polygon in polygons for _, y in polygon]
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _overlap(a: Bounds, b: Bounds) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _clip(bounds: Bounds | None, width: int, height: int) -> Bounds | None:
    if bounds is None:
        return None
    x0, y0 = max(bounds[0], 0), max(bounds[1], 0)
    x1, y1 = min(bounds[2], width - 1), min(bounds[3], height - 1)
    if x0 > x1 or y0 > y1:
        return None
    return x0, y0, x1, y1


def _mask(polygons: Sequence[Sequence[tuple[int, int]]], bounds: Bounds) -> Image.Image:
    """The polygons' pixels within `bounds` (inclusive), as a one-bit image whose top left is the bounds' corner."""
    x0, y0, x1, y1 = bounds
    mask = Image.new("1", (x1 - x0 + 1, y1 - y0 + 1), 0)
    canvas = ImageDraw.Draw(mask)
    for polygon in polygons:
        if polygon:
            canvas.polygon([(x - x0, y - y0) for x, y in polygon], fill=255, outline=255)
    return mask


def _count(mask: Image.Image) -> int:
    return mask.width * mask.height - mask.histogram()[0]
