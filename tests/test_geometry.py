import math
import random

import pytest
from PIL import Image, ImageChops, ImageDraw

from lorentz_toolkit import geometry
from lorentz_toolkit.geometry import area, box_to_polygon, iou, match, pixels


def test_a_box_covers_its_corners_inclusive() -> None:
    assert area([0, 0, 9, 9], 100, 100) == 100
    assert pixels([0, 0, 9, 9], 100, 100) == (0, 0, 9, 9)


def test_box_to_polygon_gives_the_corners() -> None:
    assert box_to_polygon([5, 10, 20, 30]) == [(5, 10), (25, 10), (25, 40), (5, 40)]


def test_identical_boxes_have_an_iou_of_1() -> None:
    assert iou([10, 20, 30, 40], [10, 20, 30, 40], 100, 100) == 1.0


def test_disjoint_boxes_have_an_iou_of_0() -> None:
    assert iou([0, 0, 9, 9], [50, 50, 9, 9], 100, 100) == 0.0


def test_touching_boxes_share_their_edge() -> None:
    # Edges are included: two boxes meeting at x = 9 share that column of 10 pixels.
    assert iou([0, 0, 9, 9], [9, 0, 9, 9], 100, 100) == pytest.approx(10 / 190)


def test_a_box_inside_one_of_twice_its_area_has_an_iou_of_half() -> None:
    inner, outer = [0, 0, 9, 9], [0, 0, 19, 9]
    assert area(inner, 100, 100) * 2 == area(outer, 100, 100)
    assert iou(inner, outer, 100, 100) == 0.5


def test_the_iou_is_symmetric() -> None:
    assert iou([0, 0, 9, 9], [5, 3, 20, 20], 100, 100) == iou([5, 3, 20, 20], [0, 0, 9, 9], 100, 100)


def test_a_box_partly_outside_the_page_is_clipped() -> None:
    # Without clipping, the IoU would be 100 / 400.
    assert iou([-10, -10, 19, 19], [0, 0, 9, 9], 100, 100) == 1.0
    assert area([95, 95, 20, 20], 100, 100) == 25


def test_a_box_outside_the_page_has_no_area_and_no_overlap() -> None:
    assert pixels([100, 0, 10, 10], 100, 100) is None
    assert area([100, 0, 10, 10], 100, 100) == 0
    assert iou([100, 0, 10, 10], [100, 0, 10, 10], 100, 100) == 0.0
    assert iou([100, 0, 10, 10], [0, 0, 9, 9], 100, 100) == 0.0


def test_fractional_coordinates_are_rounded_half_up() -> None:
    assert iou([0.4, 0.4, 9, 9], [0, 0, 9, 9], 100, 100) == 1.0
    assert iou([0.5, 0.5, 9, 9], [1, 1, 9, 9], 100, 100) == 1.0
    assert pixels([-1.5, -0.5, 3, 3], 100, 100) == (0, 0, 2, 3)


def test_matching_takes_the_best_pairs_first() -> None:
    # A best-sum assignment would pair (0, 0) and (1, 1); best-first pairs (0, 1), then (1, 2).
    ious = [[0.6, 0.7, 0.0], [0.0, 0.65, 0.3]]
    assert match(ious) == [(0, 1, 0.7), (1, 2, 0.3)]


def test_matching_stops_at_an_iou_of_0() -> None:
    assert match([[0.0, 0.0], [0.0, 0.4]]) == [(1, 1, 0.4)]
    assert match([]) == []
    assert match([[]]) == []


def test_matching_breaks_ties_by_the_lower_indices() -> None:
    assert match([[0.5, 0.5], [0.5, 0.5]]) == [(0, 0, 0.5), (1, 1, 0.5)]
    assert match([[0.2, 0.5], [0.5, 0.2]]) == [(0, 1, 0.5), (1, 0, 0.5)]


def test_matching_is_one_to_one_and_deterministic() -> None:
    generator = random.Random(7)
    ious = [[generator.choice([0.0, 0.25, 0.5, 0.75]) for _ in range(6)] for _ in range(5)]
    pairs = match(ious)
    assert len({row for row, _, _ in pairs}) == len(pairs) == len({column for _, column, _ in pairs})
    assert all(match(ious) == pairs for _ in range(3))


def drawn(box: list[float], width: int, height: int) -> Image.Image:
    """The box filled on the whole page, its outline included, its corners rounded half up."""
    page = Image.new("1", (width, height), 0)
    corners = [(math.floor(x + 0.5), math.floor(y + 0.5)) for x, y in box_to_polygon(box)]
    ImageDraw.Draw(page).polygon(corners, fill=255, outline=255)
    return page


def counted(image: Image.Image) -> int:
    return image.width * image.height - image.histogram()[0]


def test_iou_and_area_are_the_pixels_a_drawn_box_covers() -> None:
    """Counted from the boxes' bounds, they give what boxes filled on the whole page give."""
    generator = random.Random(11)

    def box(width: int, height: int) -> list[float]:
        x, y = generator.uniform(-0.2 * width, 1.1 * width), generator.uniform(-0.2 * height, 1.1 * height)
        return [x, y, generator.uniform(0.1, 0.6 * width), generator.uniform(0.1, 0.6 * height)]

    for _ in range(500):
        width, height = generator.randint(10, 120), generator.randint(10, 120)
        a, b = box(width, height), box(width, height)
        page_a, page_b = drawn(a, width, height), drawn(b, width, height)
        shared = counted(ImageChops.logical_and(page_a, page_b))
        union = counted(page_a) + counted(page_b) - shared
        assert area(a, width, height) == counted(page_a)
        assert iou(a, b, width, height) == (shared / union if union else 0.0)


# Points


BOX = [10, 20, 30, 40]  # from (10, 20) to (40, 60)
# A slanted line's polygon, as an automatic transcription gives it.
POLYGON = [[0, 0], [100, 10], [100, 30], [0, 20]]


@pytest.mark.parametrize(
    ("point", "inside", "distance"),
    [
        ((20, 30), True, 0),
        ((10, 20), True, 0),
        ((40, 60), True, 0),
        ((40, 40), True, 0),
        ((45, 40), False, 5),
        ((20, 15), False, 5),
        ((43, 64), False, 5),
        ((7, 16), False, 5),
    ],
)
def test_a_point_and_a_box(point: tuple[float, float], inside: bool, distance: float) -> None:
    assert geometry.in_box(point, BOX) is inside
    assert geometry.distance_to_box(point, BOX) == pytest.approx(distance)


@pytest.mark.parametrize(
    ("point", "inside"),
    [
        ((50, 15), True),
        ((0, 0), True),
        ((50, 5), True),  # on the top edge
        ((100, 20), True),  # on the right edge
        ((50, 4), False),
        ((50, 26), False),
        ((101, 20), False),
        ((-1, 10), False),
    ],
)
def test_a_point_and_a_polygon(point: tuple[float, float], inside: bool) -> None:
    assert geometry.in_polygon(point, POLYGON) is inside
    assert (geometry.distance_to_polygon(point, POLYGON) == 0) is inside


def test_the_distance_to_a_polygon_is_to_its_nearest_edge() -> None:
    # Below the slanted bottom edge, one pixel down: a little less than a pixel from it.
    assert geometry.distance_to_polygon((50, 26), POLYGON) == pytest.approx(1 / math.hypot(1, 0.1))
    assert geometry.distance_to_polygon((103, 34), POLYGON) == pytest.approx(5)
    assert geometry.distance_to_polygon((-3, -4), POLYGON) == pytest.approx(5)
    assert geometry.distance_to_polygon((5, 5), []) == math.inf


def test_a_concave_polygon() -> None:
    notch = [[0, 0], [30, 0], [30, 30], [20, 30], [20, 10], [10, 10], [10, 30], [0, 30]]
    assert geometry.in_polygon((5, 20), notch)
    assert not geometry.in_polygon((15, 20), notch)
    assert geometry.distance_to_polygon((15, 20), notch) == pytest.approx(5)
