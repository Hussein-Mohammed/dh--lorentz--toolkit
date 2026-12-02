import json
import shutil
from typing import Any

import pytest
from PIL import Image

from lorentz_toolkit.validate import validate
from synthetic import Task, edit_pages, write_json


def only_problem(task: Task, with_answers: bool = False) -> str:
    problems = validate("colophons", task.folder, task.answers_file if with_answers else None)
    assert len(problems) == 1, problems
    return problems[0]


def edit_task_json(task: Task, **changes: Any) -> None:
    path = task.folder / "task.json"
    description = json.loads(path.read_text(encoding="utf-8"))
    description.update(changes)
    write_json(path, {key: value for key, value in description.items() if value is not None})


def test_a_valid_folder_has_no_problems(task: Task) -> None:
    assert validate("colophons", task.folder) == []
    assert validate("colophons", task.folder, task.answers_file) == []


def test_an_unknown_task_is_refused(task: Task) -> None:
    with pytest.raises(ValueError, match="No task named"):
        validate("passim", task.folder)


def test_task_json_missing(task: Task) -> None:
    (task.folder / "task.json").unlink()
    assert only_problem(task) == "task.json is missing or isn't JSON."


@pytest.mark.parametrize("key", ["name", "version", "higher_is_better", "splits"])
def test_task_json_without_a_key(task: Task, key: str) -> None:
    edit_task_json(task, **{key: None})
    assert only_problem(task) == f"task.json has no {key!r}."


def test_task_json_naming_another_task(task: Task) -> None:
    edit_task_json(task, name="passim")
    assert only_problem(task) == "task.json names the task 'passim', not 'colophons'."


def test_task_json_naming_another_metric(task: Task) -> None:
    edit_task_json(task, metric="accuracy")
    assert only_problem(task) == "task.json names the metric 'accuracy', not 'f1_iou_0.5'."


def test_task_json_without_a_metric(task: Task) -> None:
    edit_task_json(task, metric=None)
    assert only_problem(task) == "task.json has no 'metric' or 'metrics'."


@pytest.mark.parametrize("metrics", [["f1_iou_0.5"], {"colophons": "f1_iou_0.5"}])
def test_task_json_with_metrics_as_a_list_or_a_mapping(task: Task, metrics: Any) -> None:
    edit_task_json(task, metric=None, metrics=metrics)
    assert validate("colophons", task.folder) == []
    edit_task_json(task, metric="f1_iou_0.5")
    assert validate("colophons", task.folder) == []


@pytest.mark.parametrize(
    ("metrics", "problem"),
    [
        (["f1_iou_0.5", "recall"], "task.json names the metrics ['f1_iou_0.5', 'recall'], not ['f1_iou_0.5']."),
        ({"colophons": "f1"}, "task.json names the metrics ['f1'], not ['f1_iou_0.5']."),
        ("f1_iou_0.5", "task.json's metrics aren't a list or a mapping."),
    ],
)
def test_task_json_with_wrong_metrics(task: Task, metrics: Any, problem: str) -> None:
    edit_task_json(task, metrics=metrics)
    assert only_problem(task) == problem


def test_task_json_with_wrong_split_sizes(task: Task) -> None:
    edit_task_json(task, splits={"train": 2, "dev": 3, "test": 2})
    assert only_problem(task) == "task.json gives dev 3 pages; it has 2."


def test_a_split_missing(task: Task) -> None:
    shutil.rmtree(task.folder / "dev")
    assert only_problem(task) == "The split 'dev' is missing."


def test_a_split_that_isnt_json_lines(task: Task) -> None:
    (task.folder / "dev" / "metadata.jsonl").write_text("{not json\n", encoding="utf-8")
    assert only_problem(task).startswith("dev: its pages can't be read")


@pytest.mark.parametrize("key", ["id", "file_name", "width", "height", "manuscript", "lines"])
def test_a_page_without_a_key(task: Task, key: str) -> None:
    edit_pages(task.folder / "train" / "metadata.jsonl", lambda pages: pages[0].pop(key))
    problem = only_problem(task)
    assert problem.startswith("train, ")
    assert problem.endswith(f"it has no `{key}`.")


def test_a_file_name_other_than_the_id(task: Task) -> None:
    (task.folder / "train" / "images" / "0001.jpg").rename(task.folder / "train" / "images" / "page.jpg")
    edit_pages(task.folder / "train" / "metadata.jsonl", lambda pages: pages[0].update(file_name="images/page.jpg"))
    assert only_problem(task) == "train, page 0001: its file_name is 'images/page.jpg', not 'images/0001.jpg'."


def test_two_pages_with_one_id(task: Task) -> None:
    edit_pages(task.folder / "test" / "metadata.jsonl", lambda pages: pages.append(dict(pages[0])))
    edit_task_json(task, splits={"train": 2, "dev": 2, "test": 3})
    assert only_problem(task) == "2 records have the id '0005'."


def test_two_splits_sharing_an_id(task: Task) -> None:
    shutil.copy(task.folder / "train" / "images" / "0001.jpg", task.folder / "dev" / "images" / "0001.jpg")
    edit_pages(
        task.folder / "dev" / "metadata.jsonl", lambda pages: pages[0].update(id="0001", file_name="images/0001.jpg")
    )
    assert only_problem(task) == "2 records have the id '0001'."


def test_an_image_missing(task: Task) -> None:
    (task.folder / "dev" / "images" / "0004.jpg").unlink()
    assert only_problem(task) == "dev, page 0004: its image is missing."


def test_an_image_of_another_size(task: Task) -> None:
    Image.new("RGB", (100, 150), "white").save(task.folder / "test" / "images" / "0006.jpg", "JPEG")
    assert only_problem(task) == "test, page 0006: its image is 100 × 150 pixels, not 100 × 200 as its record says."


def test_an_image_that_isnt_one(task: Task) -> None:
    (task.folder / "test" / "images" / "0006.jpg").write_bytes(b"not an image")
    assert only_problem(task) == "test, page 0006: its image can't be read."


@pytest.mark.parametrize("split", ["train", "dev"])
def test_train_or_dev_without_colophons(task: Task, split: str) -> None:
    edit_pages(task.folder / split / "metadata.jsonl", lambda pages: pages[1].pop("colophons"))
    assert only_problem(task).endswith(": it has no colophons.")


def test_test_with_colophons(task: Task) -> None:
    edit_pages(task.folder / "test" / "metadata.jsonl", lambda pages: pages[0].update(colophons=[]))
    assert only_problem(task) == "test, page 0005: it gives its colophons, which test's pages mustn't."


@pytest.mark.parametrize("box", [[10, 154, 91, 30], [10, 154, 80, 47], [-1, 154, 80, 30], [10, -2, 80, 30]])
def test_a_box_outside_its_page(task: Task, box: list[int]) -> None:
    def move(pages: list[dict[str, Any]]) -> None:
        pages[0]["colophons"][0]["boxes"].append(box)

    edit_pages(task.folder / "dev" / "metadata.jsonl", move)
    assert only_problem(task) == "dev, page 0003: colophon 1: a box of its goes outside the page."


def test_a_box_to_the_pages_edge_is_inside_it(task: Task) -> None:
    edit_pages(
        task.folder / "dev" / "metadata.jsonl", lambda pages: pages[0]["colophons"][0].update(boxes=[[0, 0, 100, 200]])
    )
    assert validate("colophons", task.folder) == []


@pytest.mark.parametrize(
    ("boxes", "problem"),
    [
        (None, "it has no boxes"),
        ([], "it has no boxes"),
        ([[10, 10, 20]], "a box of its isn't [x, y, w, h] with a positive width and height"),
        ([[10, 10, "20", 20]], "a box of its isn't [x, y, w, h] with a positive width and height"),
        ([[10, 10, 20, 20], [10, 50, 0, 20]], "a box of its isn't [x, y, w, h] with a positive width and height"),
        ([[[10, 10], [20, 10], [20, 20]]], "a box of its isn't [x, y, w, h] with a positive width and height"),
    ],
)
def test_a_colophon_without_proper_boxes(task: Task, boxes: Any, problem: str) -> None:
    def replace(pages: list[dict[str, Any]]) -> None:
        pages[0]["colophons"][0]["boxes"] = boxes

    edit_pages(task.folder / "train" / "metadata.jsonl", replace)
    assert only_problem(task) == f"train, page 0001: colophon 1: {problem}."


def test_a_colophon_given_by_polygons_only(task: Task) -> None:
    def replace(pages: list[dict[str, Any]]) -> None:
        pages[0]["colophons"][0]["regions"] = [[[10, 10], [20, 10], [20, 20]]]
        del pages[0]["colophons"][0]["boxes"]

    edit_pages(task.folder / "train" / "metadata.jsonl", replace)
    assert only_problem(task) == "train, page 0001: colophon 1: it has no boxes."


def test_a_sample_submission_that_fails_its_check(task: Task) -> None:
    write_json(task.folder / "sample_submission.json", {"0001": [{"box": [0, 0, 10, 10]}]})
    assert only_problem(task) == "sample_submission.json: Page '0001' isn't one of the split's pages."


def test_a_sample_submission_missing(task: Task) -> None:
    (task.folder / "sample_submission.json").unlink()
    assert only_problem(task) == "sample_submission.json is missing or isn't JSON."


def test_answers_lacking_a_test_page(task: Task) -> None:
    edit_pages(task.answers_file, lambda answers: answers.pop())
    assert only_problem(task, with_answers=True) == "The answers lack 1 test pages: 0006."


def test_answers_with_a_page_that_isnt_tests(task: Task) -> None:
    edit_pages(task.answers_file, lambda answers: answers.append({**answers[0], "id": "0003"}))
    assert only_problem(task, with_answers=True) == "The answers have 1 pages that aren't test's: 0003."


def test_answers_of_another_size(task: Task) -> None:
    edit_pages(task.answers_file, lambda answers: answers[0].update(height=300))
    assert only_problem(task, with_answers=True) == (
        "The answers: Page 0005: the answers give another size than its record."
    )


def test_answers_with_a_box_outside_its_page(task: Task) -> None:
    edit_pages(task.answers_file, lambda answers: answers[1]["colophons"][1]["boxes"].append([50, 190, 20, 20]))
    assert only_problem(task, with_answers=True) == (
        "The answers: Page 0006: colophon 2: a box of its goes outside the page."
    )


def test_answers_that_cant_be_read(task: Task) -> None:
    edit_pages(task.answers_file, lambda answers: answers[0].pop("colophons"))
    assert only_problem(task, with_answers=True).startswith("The answers can't be read")
