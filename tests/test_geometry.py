import random

import pytest

from lorentz_toolkit.geometry import area, box_to_polygon, iou, match, region_to_polygon


def box(x: float, y: float, w: float, h: float) -> list[list[tuple[float, float]]]:
    """A region of one part, a box."""
    return [box_to_polygon([x, y, w, h])]


def test_a_box_covers_its_corners_inclusive() -> None:
    assert area(box(0, 0, 9, 9), 100, 100) == 100


def test_identical_regions_have_an_iou_of_1() -> None:
    assert iou(box(10, 20, 30, 40), box(10, 20, 30, 40), 100, 100) == 1.0


def test_disjoint_regions_have_an_iou_of_0() -> None:
    assert iou(box(0, 0, 9, 9), box(50, 50, 9, 9), 100, 100) == 0.0


def test_touching_regions_share_their_edge() -> None:
    # Outlines are included: two boxes meeting at x = 9 share that column of 10 pixels.
    assert iou(box(0, 0, 9, 9), box(9, 0, 9, 9), 100, 100) == pytest.approx(10 / 190)


def test_a_region_inside_one_of_twice_its_area_has_an_iou_of_half() -> None:
    inner, outer = box(0, 0, 9, 9), box(0, 0, 19, 9)
    assert area(inner, 100, 100) * 2 == area(outer, 100, 100)
    assert iou(inner, outer, 100, 100) == 0.5


def test_a_box_and_the_same_box_as_a_polygon_have_an_iou_of_1() -> None:
    as_box = region_to_polygon({"box": [5, 5, 30, 40]})
    as_polygon = region_to_polygon({"polygon": [[5, 5], [35, 5], [35, 45], [5, 45]]})
    assert iou([as_box], [as_polygon], 100, 100) == 1.0


def test_a_region_partly_outside_the_page_is_clipped() -> None:
    # Without clipping, the IoU would be 100 / 400.
    assert iou(box(-10, -10, 19, 19), box(0, 0, 9, 9), 100, 100) == 1.0
    assert area(box(95, 95, 20, 20), 100, 100) == 25


def test_a_region_outside_the_page_has_no_area_and_no_overlap() -> None:
    assert area(box(100, 0, 10, 10), 100, 100) == 0
    assert iou(box(100, 0, 10, 10), box(100, 0, 10, 10), 100, 100) == 0.0
    assert iou(box(100, 0, 10, 10), box(0, 0, 9, 9), 100, 100) == 0.0


def test_fractional_coordinates_are_rounded_half_up() -> None:
    assert iou(box(0.4, 0.4, 9, 9), box(0, 0, 9, 9), 100, 100) == 1.0
    assert iou(box(0.5, 0.5, 9, 9), box(1, 1, 9, 9), 100, 100) == 1.0


def test_triangles_against_a_box() -> None:
    triangle = [[(0, 0), (20, 0), (0, 20)]]
    value = iou(triangle, box(0, 0, 20, 20), 100, 100)
    assert 0.45 < value < 0.6
    assert iou(triangle, box(0, 0, 20, 20), 100, 100) == iou(box(0, 0, 20, 20), triangle, 100, 100)


def test_a_region_in_two_parts_is_their_union() -> None:
    parts = box(0, 0, 9, 9) + box(20, 0, 9, 9)
    assert area(parts, 100, 100) == 200
    assert iou(parts, box(0, 0, 29, 9), 100, 100) == pytest.approx(200 / 300)
    assert iou(parts, box(0, 0, 9, 9), 100, 100) == 0.5
    assert iou(box(0, 0, 29, 9), parts, 100, 100) == iou(parts, box(0, 0, 29, 9), 100, 100)


def test_overlapping_parts_count_once() -> None:
    parts = box(0, 0, 9, 9) + box(5, 0, 9, 9)
    assert area(parts, 100, 100) == 150
    assert iou(parts, box(0, 0, 14, 9), 100, 100) == 1.0


def test_empty_regions() -> None:
    assert area([], 100, 100) == 0
    assert iou([], box(0, 0, 9, 9), 100, 100) == 0.0
    assert iou([[]], box(0, 0, 9, 9), 100, 100) == 0.0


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
