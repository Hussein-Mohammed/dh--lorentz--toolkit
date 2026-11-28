"""Regions on a page: polygons and boxes, their overlap (IoU) and one-to-one matching.

Regions are compared as the page's pixels they cover: each polygon is rasterised, its outline included, and clipped
to the page (`0 <= x < width`, `0 <= y < height`). A box `[x, y, w, h]` is the polygon of its four corners. A region
in several parts (a colophon running over columns) is a list of polygons, compared as their union.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Mask:
    """A region's pixels on a page: their bounds (inclusive, within the page), the pixels within the bounds as a
    one-bit image, and their number. `bounds` and `image` are None when the region covers none of the page."""

    bounds: Bounds | None
    image: Image.Image | None
    area: int


def mask(polygons: Polygons, width: int, height: int) -> Mask:
    """The pixels a region, a list of polygons, covers on a page of `width` by `height` pixels."""
    points = _pixels(polygons)
    bounds = _clip(_bounds(points), width, height)
    if bounds is None:
        return Mask(None, None, 0)
    image = _draw(points, bounds)
    return Mask(bounds, image, _count(image))


def intersection(a: Mask, b: Mask) -> int:
    """The number of pixels two masks share, compared where their bounds overlap only."""
    if a.image is None or b.image is None or a.bounds is None or b.bounds is None or not _overlap(a.bounds, b.bounds):
        return 0
    shared = (
        max(a.bounds[0], b.bounds[0]),
        max(a.bounds[1], b.bounds[1]),
        min(a.bounds[2], b.bounds[2]),
        min(a.bounds[3], b.bounds[3]),
    )
    return _count(ImageChops.logical_and(_crop(a.image, a.bounds, shared), _crop(b.image, b.bounds, shared)))


def mask_iou(a: Mask, b: Mask) -> float:
    """The intersection over union of two masks; 0 when both are empty."""
    shared = intersection(a, b)
    union = a.area + b.area - shared
    return shared / union if union else 0.0


def area(polygons: Polygons, width: int, height: int) -> int:
    """The number of the page's pixels the polygons cover together."""
    return mask(polygons, width, height).area


def iou(a: Polygons, b: Polygons, width: int, height: int) -> float:
    """The intersection over union of two regions, each a list of polygons, on a page of `width` by `height` pixels;
    0 when both are empty."""
    return mask_iou(mask(a, width, height), mask(b, width, height))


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


def _draw(polygons: Sequence[Sequence[tuple[int, int]]], bounds: Bounds) -> Image.Image:
    """The polygons' pixels within `bounds` (inclusive), as a one-bit image whose top left is the bounds' corner."""
    # Drawn in the page's own coordinates, from its top left corner, then cropped: Pillow doesn't fill a polygon shifted
    # elsewhere with exactly the same pixels, and these are the pixels the polygons cover on the page.
    image = Image.new("1", (bounds[2] + 1, bounds[3] + 1), 0)
    canvas = ImageDraw.Draw(image)
    for polygon in polygons:
        if polygon:
            canvas.polygon(polygon, fill=255, outline=255)
    return _crop(image, (0, 0, bounds[2], bounds[3]), bounds)


def _crop(image: Image.Image, bounds: Bounds, within: Bounds) -> Image.Image:
    """The part of an image covering `bounds` that lies within `within`, both inclusive and in the page's pixels."""
    return image.crop(
        (within[0] - bounds[0], within[1] - bounds[1], within[2] - bounds[0] + 1, within[3] - bounds[1] + 1)
    )


def _count(image: Image.Image) -> int:
    # The set bits of the one-bit image's bytes (rows padded with zeros): several times faster than its histogram.
    return int.from_bytes(image.tobytes(), "big").bit_count()
