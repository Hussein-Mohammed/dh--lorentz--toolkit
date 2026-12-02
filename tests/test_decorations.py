import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from lorentz_toolkit.tasks import TASKS, decorations
from lorentz_toolkit.validate import validate
from synthetic import HEIGHT, WIDTH, Task, edit_pages

# Two items on manuscript m1's pages: its first item on page 2, in the box [0, 0, 9, 9], 100 pixels; its second on
# page 1. A third item, on m2's one page.
PAGES = {
    "m1": [{"id": f"m1-{place}", "width": 100, "height": 200} for place in (1, 2, 3, 4)],
    "m2": [{"id": "m2-1", "width": 100, "height": 200}],
}


def truth(manuscript: str, page: str, box: list[int]) -> dict[str, Any]:
    return {"manuscript": manuscript, "page": page, "box": box, "width": 100, "height": 200, "pages": PAGES[manuscript]}


ANSWERS = {
    "a": truth("m1", "m1-2", [0, 0, 9, 9]),
    "b": truth("m1", "m1-1", [50, 50, 20, 20]),
    "c": truth("m2", "m2-1", [0, 100, 99, 99]),
}


def score(predictions: dict[str, Any]) -> dict[str, Any]:
    return decorations.evaluate(predictions, ANSWERS).diagnostics


# Loading


def test_the_task_is_listed() -> None:
    assert TASKS["decorations"] is decorations


def test_load_gives_each_item_its_manuscripts_pages(decorations_task: Task) -> None:
    items = decorations.load(decorations_task.folder, "test")
    assert [item["id"] for item in items] == ["0003", "0004", "0005"]
    assert [page["id"] for page in items[0]["pages"]] == ["m0003-0001", "m0003-0002", "m0003-0003", "m0003-0004"]
    assert items[0]["pages"] is items[1]["pages"]
    assert all(Path(page["image_path"]).is_file() for item in items for page in item["pages"])
    assert [Path(photo).name for photo in items[0]["rkd_photo_paths"]] == ["0003-1.jpg"]
    assert all(Path(photo).is_file() for photo in items[0]["rkd_photo_paths"])


def test_load_gives_trains_images(decorations_task: Task) -> None:
    train = decorations.load(decorations_task.folder, "train")
    assert [record["id"] for record in train] == ["KB:1", "RKD:2-1"]
    assert Path(train[0]["image_path"]).is_file() and Path(train[0]["page_image_path"]).is_file()
    assert "page_image_path" not in train[1]


def test_answers_for_dev(decorations_task: Task) -> None:
    answers = decorations.answers(decorations_task.folder, "dev")
    assert list(answers) == ["0001", "0002"]
    assert {key: value for key, value in answers["0001"].items() if key != "pages"} == {
        "manuscript": "m0001",
        "page": "m0001-0002",
        "box": [10, 20, 50, 60],
        "width": WIDTH,
        "height": HEIGHT,
    }
    assert len(answers["0001"]["pages"]) == 3


def test_answers_for_test_read_the_pages_from_the_folder_or_beside_the_answers(decorations_task: Task) -> None:
    with pytest.raises(ValueError, match="answers file"):
        decorations.answers(decorations_task.folder, "test")
    from_folder = decorations.answers(decorations_task.folder, "test", answers_file=decorations_task.answers_file)
    assert list(from_folder) == ["0003", "0004", "0005"]
    shutil.copy(
        decorations_task.folder / "test" / "metadata.jsonl", decorations_task.answers_file.parent / "pages.jsonl"
    )
    assert decorations.answers(None, "test", answers_file=decorations_task.answers_file) == from_folder


# Scoring


def test_the_right_page_with_an_iou_of_exactly_half_and_just_under() -> None:
    half = score({"a": {"page": "m1-2", "box": [0, 0, 9, 4]}})  # 50 of the box's 100 pixels
    assert (half["right_pages"], half["right_regions"], half["mean_iou"]) == (1, 1, 0.5)
    under = score({"a": {"page": "m1-2", "box": [0, 0, 9, 3]}})  # 40
    assert (under["right_pages"], under["right_regions"], under["mean_iou"]) == (1, 0, 0.4)


def test_the_right_page_without_a_box() -> None:
    d = score(
        {"a": {"page": "m1-2"}, "b": {"page": "m1-1", "box": None}, "c": {"page": "m2-1", "box": [0, 100, 99, 99]}}
    )
    assert (d["right_pages"], d["right_regions"], d["boxes_given"]) == (3, 1, 1)
    assert d["page_accuracy"] == 1.0
    assert d["region_accuracy"] == pytest.approx(1 / 3)
    assert d["mean_iou"] == pytest.approx(1 / 3)


def test_a_wrong_page_and_an_item_without_an_answer() -> None:
    d = score({"a": {"page": "m1-3", "box": [0, 0, 9, 9]}, "b": {"page": "m1-1", "box": [50, 50, 20, 20]}})
    assert (d["items"], d["right_pages"], d["right_regions"], d["boxes_given"]) == (3, 1, 1, 2)
    assert (d["page_accuracy"], d["region_accuracy"], d["mean_iou"]) == (
        pytest.approx(1 / 3),
        pytest.approx(1 / 3),
        1.0,
    )


def test_a_random_pages_accuracy() -> None:
    # One over four pages, twice, and one over one page: (1/4 + 1/4 + 1) / 3.
    assert score({})["random_page_accuracy"] == pytest.approx(0.5)
    assert score({})["page_accuracy"] == 0.0


def test_the_score_is_the_page_accuracy_with_public_plain_diagnostics() -> None:
    result = decorations.evaluate({"c": {"page": "m2-1"}}, ANSWERS)
    assert result.value == pytest.approx(1 / 3)
    assert result.higher_is_better is True
    assert list(result.diagnostics) == list(decorations.PUBLIC_DIAGNOSTICS)
    assert json.loads(json.dumps(result.to_dict()))["value"] == result.value


# Checking a submission


@pytest.mark.parametrize(
    ("submission", "problem"),
    [
        ([], "The submission isn't a mapping of the items' ids to their answers."),
        ({"z": {"page": "m1-1"}}, "Item 'z' isn't one of the split's items."),
        ({"a": "m1-1"}, 'Item a: not an answer: give {"page": "m0001-0042", "box": [x, y, w, h]}.'),
        ({"a": {"box": [0, 0, 9, 9]}}, 'Item a: not an answer: give {"page": "m0001-0042", "box": [x, y, w, h]}.'),
        ({"a": {"page": "m2-1"}}, "Item a: 'm2-1' isn't a page of its manuscript, m1."),
        ({"a": {"page": "m1-9"}}, "Item a: 'm1-9' isn't a page of its manuscript, m1."),
        ({"a": {"page": ["m1-1"]}}, "Item a: ['m1-1'] isn't a page of its manuscript, m1."),
        ({"a": {"page": "m1-1", "box": [0, 0, 9]}}, "Item a: its box isn't four numbers [x, y, w, h]."),
        ({"a": {"page": "m1-1", "box": [0, 0, 0, 9]}}, "Item a: a box of zero width or height."),
        ({"a": {"page": "m1-1", "box": [100, 0, 9, 9]}}, "Item a: entirely outside its page (100 × 200 pixels)."),
    ],
)
def test_check_submission_names_each_problem(submission: Any, problem: str) -> None:
    assert decorations.check_submission(submission, ANSWERS) == [problem]


def test_valid_answers() -> None:
    assert decorations.check_submission({}, ANSWERS) == []
    valid = {
        "a": {"page": "m1-4"},
        "b": {"page": "m1-1", "box": None},
        "c": {"page": "m2-1", "box": [-5, -5, 9.5, 300]},
    }
    assert decorations.check_submission(valid, ANSWERS) == []


def test_check_submission_takes_the_items_as_loaded(decorations_task: Task) -> None:
    items = decorations.load(decorations_task.folder, "test")
    assert decorations.check_submission({"0005": {"page": "m0004-0001"}}, items) == []
    assert decorations.check_submission({"0005": {"page": "m0003-0001"}}, items) == [
        "Item 0005: 'm0003-0001' isn't a page of its manuscript, m0004."
    ]


def test_evaluate_refuses_what_check_submission_refuses() -> None:
    with pytest.raises(ValueError, match="isn't a page of its manuscript"):
        decorations.evaluate({"a": {"page": "m2-1"}}, ANSWERS)


# The baseline


def test_random_draws_a_page_of_the_items_manuscript_with_a_box_over_its_middle(decorations_task: Task) -> None:
    items = decorations.load(decorations_task.folder, "test")
    predictions = decorations.predict(items, decorations.baselines(decorations_task.folder)["random"])
    assert list(predictions) == ["0003", "0004", "0005"]
    assert predictions["0005"] == {"page": "m0004-0001", "box": [10, 20, 80, 160]}
    assert all(
        answer["page"].startswith(item["manuscript"]) for item, answer in zip(items, predictions.values(), strict=True)
    )
    assert decorations.check_submission(predictions, items) == []


def test_random_is_the_same_whatever_the_items_order(decorations_task: Task) -> None:
    items = decorations.load(decorations_task.folder, "test")
    assert decorations.predict(items, decorations.random_page) == decorations.predict(
        items[::-1], decorations.random_page
    )
    assert decorations.predict(items[1:], decorations.random_page)["0004"] == decorations.random_page(items[1])


def test_the_summary(decorations_task: Task) -> None:
    answers = decorations.answers(decorations_task.folder, "dev")
    text = decorations.summary(decorations.evaluate({"0002": {"page": "m0002-0001", "box": [0, 0, 100, 200]}}, answers))
    assert text.splitlines() == [
        "Decorations — location, Page accuracy: 0.5000 (higher is better)",
        "Decorations — region, Region accuracy: 0.5000 (higher is better)",
        "mean IoU on the right pages 1.0000; a random page's accuracy 0.4167",
        "2 items: 1 right pages, 1 right regions; 1 boxes given",
    ]


# The validator


def test_the_synthetic_folder_is_valid(decorations_task: Task) -> None:
    assert validate("decorations", decorations_task.folder, decorations_task.answers_file) == []


def only_problem(task: Task, with_answers: bool = False) -> str:
    problems = validate("decorations", task.folder, task.answers_file if with_answers else None)
    assert len(problems) == 1, problems
    return problems[0]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"page": "m0002-0001"}, "dev, item 0001: its page 'm0002-0001' isn't one of its manuscript's."),
        ({"box": [60, 20, 50, 60]}, "dev, item 0001: its box isn't [x, y, w, h] inside its page."),
        ({"box": [10, 20, 0, 60]}, "dev, item 0001: its box isn't [x, y, w, h] inside its page."),
        ({"manuscript": "m0009"}, "dev, item 0001: its manuscript, m0009, has no pages."),
        ({"rkd_photos": ["rkd_photos/0001-2.jpg"]}, "dev, item 0001: its photo"),
    ],
)
def test_a_dev_item_out_of_shape(decorations_task: Task, change: dict[str, Any], problem: str) -> None:
    edit_pages(decorations_task.folder / "dev" / "items.jsonl", lambda items: items[0].update(change))
    assert only_problem(decorations_task).startswith(problem)


def test_a_test_item_giving_its_answer(decorations_task: Task) -> None:
    edit_pages(decorations_task.folder / "test" / "items.jsonl", lambda items: items[0].update(page="m0003-0001"))
    assert only_problem(decorations_task) == "test, item 0003: it gives its page, which test's items mustn't."


def test_the_splits_sizes_count_items_and_images(decorations_task: Task) -> None:
    edit_pages(decorations_task.folder / "test" / "items.jsonl", lambda items: items.pop())
    problems = validate("decorations", decorations_task.folder)
    assert "task.json gives test 3 items; it has 2." in problems


def test_trains_images(decorations_task: Task) -> None:
    (decorations_task.folder / "train" / "images" / "kb-1-page.jpg").unlink()
    assert only_problem(decorations_task) == "train, image KB:1: its page's image is missing."


def test_the_pages_images_and_ids(decorations_task: Task) -> None:
    (decorations_task.folder / "test" / "images" / "m0003" / "0004.jpg").unlink()
    assert only_problem(decorations_task) == "test, page m0003-0004: its image is missing."
    shutil.copy(
        decorations_task.folder / "test" / "images" / "m0003" / "0001.jpg",
        decorations_task.folder / "test" / "images" / "m0003" / "0004.jpg",
    )
    edit_pages(decorations_task.folder / "dev" / "metadata.jsonl", lambda pages: pages[4].update(id="m0002-0001"))
    assert only_problem(decorations_task) == "1 page ids are given twice or more: m0002-0001."


def test_answers_out_of_shape(decorations_task: Task) -> None:
    edit_pages(decorations_task.answers_file, lambda answers: answers[0].update(page="m0004-0001"))
    assert only_problem(decorations_task, with_answers=True) == (
        "The answers: Item 0003: its page 'm0004-0001' isn't one of its manuscript's."
    )
    edit_pages(decorations_task.answers_file, lambda answers: answers[0].update(page="m0003-0002", height=300))
    assert only_problem(decorations_task, with_answers=True) == (
        "The answers: Item 0003: the answers give its page another size than its record."
    )
    edit_pages(decorations_task.answers_file, lambda answers: answers.pop())
    problems = validate("decorations", decorations_task.folder, decorations_task.answers_file)
    assert "The answers lack 1 test items: 0005." in problems


def test_the_answers_scored_as_a_submission(decorations_task: Task) -> None:
    answers = decorations.answers(decorations_task.folder, "test", answers_file=decorations_task.answers_file)
    perfect = {item_id: {"page": answer["page"], "box": answer["box"]} for item_id, answer in answers.items()}
    result = decorations.evaluate(perfect, answers)
    assert (result.value, result.diagnostics["region_accuracy"]) == (1.0, 1.0)
