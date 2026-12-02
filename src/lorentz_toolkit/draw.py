"""A page drawn with boxes, points and lines, for notebooks."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from PIL import Image, ImageDraw

from lorentz_toolkit import geometry

TRUTH = (0, 160, 60)  # the page's colophons or beginnings, or the true boxes given
REGIONS = (220, 0, 120)  # the boxes and points given
LINES = (0, 100, 255)  # the lines' baselines
HEIGHT = 1000  # the height a page is scaled down to, by default


def draw(
    page: Mapping[str, Any],
    regions: Sequence[Mapping[str, Any]] | None = None,
    truth: bool | Iterable[Sequence[float]] = True,
    lines: bool = False,
    scale: float | None = None,
    points: Sequence[Mapping[str, Any]] | None = None,
) -> Image.Image:
    """The page's image with the true boxes (in green), the given boxes and points (in magenta: `{"box": [x, y, w,
    h]}` and `{"point": [x, y]}`, as submissions give them), and the lines' baselines (in blue, when `lines`).

    `truth`: the boxes of the page's colophons or beginnings, when it has them (True), none (False), or the boxes
    given, `[x, y, w, h]` each. `scale` multiplies the image's size; by default, the page is scaled down to at most
    1000 pixels high.
    """
    with Image.open(page["image_path"]) as image:
        image = image.convert("RGB")
    if scale is None:
        scale = min(1.0, HEIGHT / image.height)
    if scale != 1.0:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    canvas = ImageDraw.Draw(image)
    width = max(2, round(image.height / 300))
    if lines:
        for line in page.get("lines", []):
            _polyline(canvas, line["baseline"], scale, LINES, max(1, width // 2), closed=False)
    if truth is True:
        found = [*page.get("colophons", []), *page.get("beginnings", [])]
        true_boxes = [box for item in found for box in item["boxes"]]
    else:
        true_boxes = list(truth or [])
    for box in true_boxes:
        _polyline(canvas, geometry.box_to_polygon(box), scale, TRUTH, width, closed=True)
    for region in regions or []:
        _polyline(canvas, geometry.box_to_polygon(region["box"]), scale, REGIONS, width, closed=True)
    radius = 3 * width
    for point in points or []:
        x, y = point["point"][0] * scale, point["point"][1] * scale
        canvas.ellipse([x - radius, y - radius, x + radius, y + radius], fill=REGIONS)
    return image


def _polyline(
    canvas: ImageDraw.ImageDraw,
    points: Sequence[Sequence[float]],
    scale: float,
    colour: tuple[int, int, int],
    width: int,
    closed: bool,
) -> None:
    scaled = [(x * scale, y * scale) for x, y in points]
    if closed and scaled:
        scaled.append(scaled[0])
    if len(scaled) > 1:
        canvas.line(scaled, fill=colour, width=width, joint="curve")
