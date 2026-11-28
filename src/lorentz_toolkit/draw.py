"""A page drawn with regions and lines, for notebooks."""

from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image, ImageDraw

from lorentz_toolkit import geometry

TRUTH = (0, 160, 60)  # the page's colophons
REGIONS = (220, 0, 120)  # the regions given
LINES = (0, 100, 255)  # the lines' baselines
HEIGHT = 1000  # the height a page is scaled down to, by default


def draw(
    page: Mapping[str, Any],
    regions: Sequence[Mapping[str, Any]] | None = None,
    truth: bool = True,
    lines: bool = False,
    scale: float | None = None,
) -> Image.Image:
    """The page's image with its colophons' regions (in green, when it has them and `truth`), the given regions (in
    magenta: `{"box": ...}` or `{"polygon": ...}`, as a submission gives them), and the lines' baselines (in blue,
    when `lines`).

    `scale` multiplies the image's size; by default, the page is scaled down to at most 1000 pixels high.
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
    if truth:
        for colophon in page.get("colophons", []):
            for region in colophon["regions"]:
                _polyline(canvas, region, scale, TRUTH, width, closed=True)
    for region in regions or []:
        _polyline(canvas, geometry.region_to_polygon(region), scale, REGIONS, width, closed=True)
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
