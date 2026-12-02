from PIL import Image

from lorentz_toolkit.draw import LINES, REGIONS, TRUTH, draw
from lorentz_toolkit.tasks import beginnings, colophons
from synthetic import Task


def colours(image: Image.Image) -> set[tuple[int, int, int]]:
    return {colour for _, colour in image.getcolors(maxcolors=image.width * image.height)}


def test_a_page_is_drawn_with_its_colophons(task: Task) -> None:
    page = colophons.load(task.folder, "dev")[0]
    image = draw(page)
    assert image.size == (100, 200)
    assert TRUTH in colours(image)
    assert REGIONS not in colours(image)
    assert TRUTH not in colours(draw(page, truth=False))


def test_regions_and_lines_are_drawn_in_their_colours(task: Task) -> None:
    page = colophons.load(task.folder, "test")[0]
    image = draw(page, regions=[{"box": [10, 10, 50, 50]}, {"box": [0, 0, 30, 30]}], lines=True)
    assert {REGIONS, LINES} <= colours(image)
    assert TRUTH not in colours(image)


def test_a_page_is_scaled(task: Task) -> None:
    page = colophons.load(task.folder, "dev")[0]
    assert draw(page, scale=0.5).size == (50, 100)
    assert draw(page, scale=2).size == (200, 400)


def test_a_tall_page_is_scaled_down_by_default(task: Task) -> None:
    page = colophons.load(task.folder, "dev")[0]
    Image.new("RGB", (1500, 2500), "white").save(page["image_path"], "JPEG")
    assert draw(page).size == (600, 1000)


def test_each_box_of_a_colophon_is_drawn(task: Task) -> None:
    page = colophons.load(task.folder, "dev")[0]
    page["colophons"] = [{"boxes": [[5, 5, 35, 35], [60, 120, 35, 70]]}]
    image = draw(page)
    assert image.getpixel((5, 20)) == TRUTH
    assert image.getpixel((95, 150)) == TRUTH


def test_a_page_with_its_beginnings_and_points(beginnings_task: Task) -> None:
    page = beginnings.load(beginnings_task.folder, "dev")[0]
    image = draw(page, points=[{"point": [50, 150], "records": []}])
    assert image.getpixel((10, 40)) == TRUTH  # the first beginning's box, from line 0 to line 2
    assert image.getpixel((50, 150)) == REGIONS
    assert image.getpixel((50, 144)) == REGIONS  # a disc, not a dot
    assert REGIONS not in colours(draw(page))


def test_true_boxes_given(task: Task) -> None:
    page = colophons.load(task.folder, "test")[0]
    image = draw(page, truth=[[5, 5, 35, 35]])
    assert image.getpixel((5, 20)) == TRUTH
    assert TRUTH not in colours(draw(page))
