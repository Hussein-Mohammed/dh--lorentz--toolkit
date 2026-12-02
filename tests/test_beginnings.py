import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from lorentz_toolkit.tasks import TASKS, beginnings
from lorentz_toolkit.validate import validate
from synthetic import Task, edit_pages, write_json

# A page of 1000 by 1000 pixels: 1% of its height is 10 pixels. Its one line lies below the box, beyond it.
LINE = {"text": "", "baseline": [[100, 320], [700, 320]], "polygon": [[100, 300], [700, 300], [700, 330], [100, 330]]}


def page(*found: dict[str, Any]) -> dict[str, Any]:
    return {"width": 1000, "height": 1000, "manuscript": "m1", "lines": [LINE], "beginnings": list(found)}


def opening(box: list[int], records: list[int] | None = None, lines: list[int] | None = None) -> dict[str, Any]:
    """A beginning in the box, holding the page's line when `lines` says so."""
    return {"boxes": [box], "lines": lines or [], "records": records or []}


def points(*given: tuple[float, float] | tuple[float, float, list[int]]) -> list[dict[str, Any]]:
    return [{"point": [x, y], "records": rest[0] if rest else []} for x, y, *rest in given]


def score(predictions: dict[str, Any], answers: dict[str, Any]) -> dict[str, Any]:
    return beginnings.evaluate(predictions, beginnings.Answers(answers)).diagnostics


# Loading


def test_the_task_is_listed() -> None:
    assert TASKS["beginnings"] is beginnings


def test_load_and_the_inventory(beginnings_task: Task) -> None:
    pages = beginnings.load(beginnings_task.folder, "dev")
    assert [page["id"] for page in pages] == ["0002", "0003"]
    assert all(Path(page["image_path"]).is_file() for page in pages)
    assert [record["id"] for record in beginnings.inventory(beginnings_task.folder)] == [101, 102, 103]


def test_answers_for_dev_with_the_inventorys_ids(beginnings_task: Task) -> None:
    answers = beginnings.answers(beginnings_task.folder, "dev")
    assert list(answers) == ["0002", "0003"]
    assert set(answers["0002"]) == {"width", "height", "manuscript", "lines", "beginnings"}
    assert answers.inventory == {101, 102, 103}


def test_answers_for_test_read_the_inventory_from_the_folder_or_beside_the_answers(beginnings_task: Task) -> None:
    with pytest.raises(ValueError, match="answers file"):
        beginnings.answers(beginnings_task.folder, "test")
    from_folder = beginnings.answers(beginnings_task.folder, "test", answers_file=beginnings_task.answers_file)
    assert list(from_folder) == ["0004", "0005"]
    with pytest.raises(FileNotFoundError):
        beginnings.answers(None, "test", answers_file=beginnings_task.answers_file)
    shutil.copy(beginnings_task.folder / "inventory.jsonl", beginnings_task.answers_file.parent / "inventory.jsonl")
    beside = beginnings.answers(None, "test", answers_file=beginnings_task.answers_file)
    assert beside == from_folder
    assert beside.inventory == from_folder.inventory == {101, 102, 103}


# Finding a beginning


@pytest.mark.parametrize(
    ("point", "found"),
    [
        ((150, 50), True),  # inside the box
        ((100, 40), True),  # on its corner
        ((650, 315), True),  # inside the line's polygon, outside the box
        ((700, 330), True),  # on its corner
        ((150, 109), True),  # 0.9% of the page's height below the box
        ((150, 111), False),  # 1.1%
        ((709, 315), True),  # 0.9% to the right of the line's polygon
        ((711, 315), False),  # 1.1%
        ((150, 341), False),  # 1.1% below the polygon
    ],
)
def test_a_point_finds_a_beginning_in_or_near_its_boxes_and_lines(point: tuple[int, int], found: bool) -> None:
    answers = {"a": page(opening([100, 40, 500, 60], lines=[0]))}
    assert score({"a": points(point)}, answers)["found"] == int(found)


def test_a_point_near_the_box_but_not_its_lines_is_far_from_a_beginning_without_them() -> None:
    answers = {"a": page(opening([100, 40, 500, 60]))}
    assert score({"a": points((650, 315))}, answers)["found"] == 0


def test_a_point_in_a_reading_and_its_homily_goes_where_its_link_is_right() -> None:
    # The gospel reading, without records, inside the homily's box.
    reading, homily = opening([100, 100, 300, 100]), opening([100, 100, 600, 400], records=[202])
    answers = {"a": page(reading, homily)}
    alone = score({"a": points((150, 150, [202]))}, answers)
    assert (alone["found"], alone["right_links"]) == (1, 1)
    # A second point in both, without records: both found, the link still right, in either order.
    both = score({"a": points((150, 150, [202]), (300, 180))}, answers)
    assert (both["found"], both["right_links"], both["false_positives"]) == (2, 1, 0)
    other = score({"a": points((300, 180), (150, 150, [202]))}, answers)
    assert (other["found"], other["right_links"]) == (2, 1)
    # A second point in the homily alone: finding both comes first, so the linked point goes to the reading.
    apart = score({"a": points((150, 150, [202]), (600, 400))}, answers)
    assert (apart["found"], apart["right_links"]) == (2, 0)


def test_as_many_found_comes_before_right_links() -> None:
    # The point in both boxes links to the homily's record; given to the homily, it would leave the reading unfound.
    reading, homily = opening([100, 100, 300, 100], records=[201]), opening([100, 100, 600, 400], records=[202])
    answers = {"a": page(reading, homily)}
    d = score({"a": points((150, 150, [202]), (600, 400, [201]))}, answers)
    assert (d["found"], d["right_links"]) == (2, 0)


def test_two_points_in_one_beginning() -> None:
    d = score({"a": points((150, 50), (160, 60))}, {"a": page(opening([100, 40, 500, 60]))})
    assert (d["found"], d["false_positives"], d["missed"]) == (1, 1, 0)
    assert (d["precision"], d["recall"], d["f1"]) == (0.5, 1.0, pytest.approx(2 / 3))


def test_links_right_wrong_unmatched_and_without_records() -> None:
    answers = {
        "a": page(opening([0, 0, 100, 100], records=[1, 2]), opening([0, 500, 100, 100], records=[3])),
        "b": page(opening([0, 0, 100, 100])),  # its text isn't in the inventory
    }
    predictions = {
        "a": points((50, 50, [2, 9]), (50, 550, [9, 3]), (900, 900, [3])),  # right; wrong but right at 3; unmatched
        "b": points((50, 50, [1])),  # a link where none is right
    }
    d = score(predictions, answers)
    assert (d["found"], d["false_positives"], d["missed"]) == (3, 1, 0)
    assert (d["links_given"], d["right_links"], d["linked_beginnings"]) == (4, 1, 2)
    assert d["links_precision"] == 1 / 4
    assert d["links_recall"] == 1 / 2
    assert d["links_f1"] == pytest.approx(2 / 6)
    assert d["links_recall_at_3"] == 2 / 2


def test_recall_at_three_counts_a_matched_points_three_records() -> None:
    answers = {"a": page(opening([0, 0, 100, 100], records=[7]), opening([0, 500, 100, 100], records=[8]))}
    d = score({"a": points((50, 50, [1, 2, 7]), (50, 550, [1, 2, 3]))}, answers)
    assert (d["right_links"], d["links_recall"], d["links_recall_at_3"]) == (0, 0.0, 0.5)


def test_empty_pages() -> None:
    answers = {"a": page(), "b": page(opening([0, 0, 100, 100], records=[1]))}
    d = score({}, answers)
    assert (d["pages"], d["beginnings"], d["points"], d["missed"]) == (2, 1, 0, 1)
    assert (d["precision"], d["recall"], d["f1"], d["links_f1"]) == (0.0, 0.0, 0.0, 0.0)
    d = score({"a": points((50, 50, [1]))}, answers)
    assert (d["false_positives"], d["links_given"], d["right_links"]) == (1, 1, 0)


def test_the_score_is_the_beginnings_f1_with_public_plain_diagnostics() -> None:
    result = beginnings.evaluate({"a": points((50, 50, [1]))}, {"a": page(opening([0, 0, 100, 100], records=[1]))})
    assert result.value == 1.0
    assert result.higher_is_better is True
    assert list(result.diagnostics) == list(beginnings.PUBLIC_DIAGNOSTICS)
    assert json.loads(json.dumps(result.to_dict()))["diagnostics"]["links_f1"] == 1.0


def test_the_matching_is_the_best_and_doesnt_vary() -> None:
    finds = [[True, True, False], [True, False, False], [False, True, True]]
    right = [[False, True, False], [True, False, False], [False, False, True]]
    among = [[False] * 3] * 3
    assert beginnings.match(finds, right, among) == [(1, 0), (0, 1), (2, 2)]
    assert beginnings.match([], [], []) == []
    assert beginnings.match([[False]], [[False]], [[False]]) == []


# Checking a submission

PAGES = beginnings.Answers({"a": {"width": 100, "height": 200}}, frozenset({3716, 1}))


@pytest.mark.parametrize(
    ("submission", "problem"),
    [
        ([], "The submission isn't a mapping of the pages' ids to their points."),
        ({"b": []}, "Page 'b' isn't one of the split's pages."),
        ({"a": {"point": [1, 1]}}, "Page a: its points aren't a list."),
        ({"a": points(*[(1, 1)] * 21)}, "Page a: 21 points; at most 20 a page."),
        ({"a": [[1, 1]]}, 'Page a, point 1: not a point: give {"point": [x, y], "records": [id, ...]}.'),
        ({"a": [{"point": [1]}]}, "Page a, point 1: its point isn't two numbers [x, y]."),
        ({"a": [{"point": [True, 1]}]}, "Page a, point 1: its point isn't two numbers [x, y]."),
        ({"a": points((101, 5))}, "Page a, point 1: its point is outside the page (100 × 200 pixels)."),
        ({"a": points((5, -1))}, "Page a, point 1: its point is outside the page (100 × 200 pixels)."),
        ({"a": points((5, 5, [1, 1, 1, 1]))}, "Page a, point 1: 4 records; at most 3 a point."),
        ({"a": points((5, 5, ["3716"]))}, 'Page a, point 1: give the number 3716, not the text "3716".'),
        ({"a": points((5, 5, [True]))}, "Page a, point 1: its record true isn't an inventory id, a whole number."),
        ({"a": points((5, 5, [3716.0]))}, "Page a, point 1: its record 3716.0 isn't an inventory id, a whole number."),
        ({"a": points((5, 5, [99]))}, "Page a, point 1: its record 99 isn't in the inventory."),
        (
            {"a": [{"point": [5, 5], "records": 1}]},
            "Page a, point 1: its records aren't a list of the inventory's ids.",
        ),
    ],
)
def test_check_submission_names_each_problem(submission: Any, problem: str) -> None:
    assert beginnings.check_submission(submission, PAGES) == [problem]


def test_valid_points() -> None:
    assert beginnings.check_submission({}, PAGES) == []
    edges = [{"point": [0, 0]}, {"point": [100, 200], "records": None}, {"point": [50.5, 3], "records": [3716, 1]}]
    assert beginnings.check_submission({"a": edges + points(*[(1, 1)] * 17)}, PAGES) == []


def test_without_the_inventory_ids_are_checked_as_whole_numbers(beginnings_task: Task) -> None:
    test = beginnings.load(beginnings_task.folder, "test")
    assert beginnings.check_submission({"0004": points((5, 5, [99]))}, test) == []
    assert beginnings.check_submission({"0004": points((5, 5, [99]))}, test, inventory=[101]) == [
        "Page 0004, point 1: its record 99 isn't in the inventory."
    ]
    answers = beginnings.answers(beginnings_task.folder, "test", answers_file=beginnings_task.answers_file)
    assert beginnings.check_submission({"0004": points((5, 5, [99]))}, answers) != []


def test_evaluate_refuses_what_check_submission_refuses() -> None:
    with pytest.raises(ValueError, match="isn't in the inventory"):
        beginnings.evaluate({"a": points((5, 5, [99]))}, PAGES)


# The baselines


def test_rubrics_points_at_the_start_of_each_run_of_rubric_lines(beginnings_task: Task) -> None:
    (first,) = beginnings.load(beginnings_task.folder, "train")
    assert beginnings.rubrics(first) == [{"point": [10, 20], "records": []}]
    texts = ["lorem", "Incipit", "sermo", "ipsum", "lectio", "vitam", "dolor"]
    lines = [{"text": text, "baseline": [[5, index], [9, index]]} for index, text in enumerate(texts)]
    assert [point["point"] for point in beginnings.rubrics({"lines": lines})] == [[5, 1], [5, 4]]


def test_incipits_points_at_the_texts_that_open_as_records_do(beginnings_task: Task) -> None:
    (first,) = beginnings.load(beginnings_task.folder, "train")
    incipits = beginnings.baselines(beginnings_task.folder)["incipits"]
    # The first text's rubric is on the line above it: the point goes there.
    assert incipits(first) == [
        {"point": [10, 20], "records": [101, 103, 102]},
        {"point": [10, 110], "records": [102, 103, 101]},
    ]
    # Only records sharing a trigram with the text are ranked.
    assert [id_ for _, id_ in incipits.nearest("Beatus uir qui non abiit")] == [103, 101]
    assert incipits.nearest("") == []


def test_incipits_points_no_more_than_a_page_takes() -> None:
    # 45 lines opening as the record does, each followed by two lines like no record.
    texts = ["beatus uir qui", "zzz", "zzz"] * 45
    lines = [{"text": text, "baseline": [[5, index], [9, index]]} for index, text in enumerate(texts)]
    incipits = beginnings.Incipits([{"id": 1, "incipit": "beatus uir qui"}], threshold=0.3)
    assert len(incipits({"lines": lines})) == beginnings.MAX_POINTS


def test_the_baselines_predict_every_page_validly(beginnings_task: Task) -> None:
    answers = beginnings.answers(beginnings_task.folder, "dev")
    pages = beginnings.load(beginnings_task.folder, "dev")
    for name, method in beginnings.baselines(beginnings_task.folder).items():
        predictions = beginnings.predict(pages, method)
        assert list(predictions) == ["0002", "0003"]
        assert beginnings.check_submission(predictions, answers) == [], name
    incipits = beginnings.evaluate(
        beginnings.predict(pages, beginnings.baselines(beginnings_task.folder)["incipits"]), answers
    )
    # Both texts of page 0002 found and linked; page 0003, where nothing begins, has the same lines: two false points.
    assert (incipits.diagnostics["found"], incipits.diagnostics["right_links"]) == (2, 2)
    assert incipits.diagnostics["false_positives"] == 2


def test_the_summary(beginnings_task: Task) -> None:
    answers = beginnings.answers(beginnings_task.folder, "dev")
    text = beginnings.summary(
        beginnings.evaluate(
            beginnings.predict(beginnings.load(beginnings_task.folder, "dev"), beginnings.rubrics), answers
        )
    )
    assert text.splitlines()[:2] == [
        "Beginnings — identification, F1: 0.5000 (higher is better)",
        "Beginnings — linking, F1: 0.0000 (higher is better)",
    ]
    assert "2 pages, 2 beginnings, 2 points: 1 found, 1 false positives, 1 missed; 0 links given" in text


# The validator


def test_the_synthetic_folder_is_valid(beginnings_task: Task) -> None:
    assert validate("beginnings", beginnings_task.folder, beginnings_task.answers_file) == []


def only_problem(task: Task, with_answers: bool = False) -> str:
    problems = validate("beginnings", task.folder, task.answers_file if with_answers else None)
    assert len(problems) == 1, problems
    return problems[0]


def test_the_inventorys_ids_unique_whole_numbers(beginnings_task: Task) -> None:
    path = beginnings_task.folder / "inventory.jsonl"
    edit_pages(path, lambda records: records.append({"id": 101, "incipit": "again"}))
    assert only_problem(beginnings_task) == "inventory.jsonl: 1 ids are given twice or more: 101."
    edit_pages(path, lambda records: records.__setitem__(-1, {"id": "104", "incipit": "text"}))
    assert only_problem(beginnings_task) == "inventory.jsonl: a record's id isn't a whole number."


def test_records_the_inventory_lacks(beginnings_task: Task) -> None:
    edit_pages(
        beginnings_task.folder / "dev" / "metadata.jsonl", lambda pages: pages[0]["beginnings"][1].update(records=[999])
    )
    assert only_problem(beginnings_task) == "dev: 1 records aren't in the inventory: 999."
    edit_pages(
        beginnings_task.folder / "dev" / "metadata.jsonl", lambda pages: pages[0]["beginnings"][1].update(records=[102])
    )
    write_json(beginnings_task.folder / "sample_submission.json", {"0004": points((10, 20, [998]))})
    assert only_problem(beginnings_task) == "sample_submission.json: 1 records aren't in the inventory: 998."
    write_json(beginnings_task.folder / "sample_submission.json", {})
    edit_pages(beginnings_task.answers_file, lambda pages: pages[0]["beginnings"][0].update(records=[997]))
    assert only_problem(beginnings_task, with_answers=True) == (
        "The answers: Page 0004: records not in the inventory: 997."
    )


def test_test_pages_without_beginnings_and_dev_pages_with_them(beginnings_task: Task) -> None:
    edit_pages(beginnings_task.folder / "test" / "metadata.jsonl", lambda pages: pages[0].update(beginnings=[]))
    assert only_problem(beginnings_task) == "test, page 0004: it gives its beginnings, which test's pages mustn't."
    edit_pages(beginnings_task.folder / "test" / "metadata.jsonl", lambda pages: pages[0].pop("beginnings"))
    edit_pages(beginnings_task.folder / "dev" / "metadata.jsonl", lambda pages: pages[1].pop("beginnings"))
    assert only_problem(beginnings_task) == "dev, page 0003: it has no beginnings."


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"boxes": []}, "beginning 1: it has no boxes"),
        ({"boxes": [[90, 10, 20, 10]]}, "beginning 1: a box of its isn't [x, y, w, h] inside the page"),
        ({"lines": [10]}, "beginning 1: its lines aren't positions in the page's lines"),
        ({"records": ["101"]}, "beginning 1: its records aren't the inventory's ids"),
    ],
)
def test_a_beginning_out_of_shape(beginnings_task: Task, change: dict[str, Any], problem: str) -> None:
    edit_pages(
        beginnings_task.folder / "train" / "metadata.jsonl", lambda pages: pages[0]["beginnings"][0].update(change)
    )
    found = validate("beginnings", beginnings_task.folder)
    assert f"train, page 0001: {problem}." in found


def test_a_line_without_its_polygon(beginnings_task: Task) -> None:
    edit_pages(beginnings_task.folder / "dev" / "metadata.jsonl", lambda pages: pages[0]["lines"][3].pop("polygon"))
    assert only_problem(beginnings_task) == "dev, page 0002: a line of its lacks its text, baseline or polygon."


def test_the_answers_scored_as_a_submission(beginnings_task: Task) -> None:
    answers = beginnings.answers(beginnings_task.folder, "test", answers_file=beginnings_task.answers_file)
    predictions = {
        page_id: [{"point": found["boxes"][0][:2], "records": found["records"][:1]} for found in page["beginnings"]]
        for page_id, page in answers.items()
    }
    result = beginnings.evaluate(predictions, answers)
    assert (result.value, result.diagnostics["links_f1"]) == (1.0, 1.0)
