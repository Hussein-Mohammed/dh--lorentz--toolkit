import json
from pathlib import Path
from typing import Any

import pytest

from lorentz_toolkit.tasks import TASKS, Score, colophons
from synthetic import TEXTS, Task, line, lines_box, page


def answer(manuscript: str, *boxes: list[int], features: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """A page of 100 by 100 pixels with a colophon in each box."""
    features = features or [{} for _ in boxes]
    return {
        "width": 100,
        "height": 100,
        "manuscript": manuscript,
        "colophons": [{"boxes": [box], "features": feature} for box, feature in zip(boxes, features, strict=True)],
    }


def answer_in_parts(*parts: list[int]) -> dict[str, Any]:
    """A page of 100 by 100 pixels with one colophon, a box for each of its parts."""
    return {"width": 100, "height": 100, "manuscript": "m1", "colophons": [{"boxes": list(parts)}]}


def boxes(*boxes: list[int]) -> list[dict[str, Any]]:
    return [{"box": box} for box in boxes]


# Loading


def test_the_task_is_listed() -> None:
    assert TASKS["colophons"] is colophons


def test_load_gives_the_pages_with_their_images(task: Task) -> None:
    pages = colophons.load(task.folder, "dev")
    assert [page["id"] for page in pages] == ["0003", "0004"]
    assert all(Path(page["image_path"]).is_absolute() and Path(page["image_path"]).is_file() for page in pages)


def test_answers_come_from_the_pages_for_dev(task: Task) -> None:
    answers = colophons.answers(task.folder, "dev")
    assert list(answers) == ["0003", "0004"]
    assert set(answers["0003"]) == {"width", "height", "manuscript", "colophons"}
    assert answers["0003"]["colophons"][0]["boxes"] == [lines_box(8, 9)]


def test_answers_for_test_need_the_answers_file(task: Task) -> None:
    with pytest.raises(ValueError, match="answers file"):
        colophons.answers(task.folder, "test")
    answers = colophons.answers(task.folder, "test", answers_file=task.answers_file)
    assert list(answers) == ["0005", "0006"]
    assert len(answers["0006"]["colophons"]) == 2
    # Only what the metric needs: no identifiers.
    assert set(answers["0005"]) == {"width", "height", "manuscript", "colophons"}


# The metric


def test_f1_precision_and_recall_with_a_miss_and_a_false_positive() -> None:
    answers = {
        "a": answer("m1", [0, 0, 9, 9]),  # found
        "b": answer("m1", [50, 50, 9, 9]),  # a disjoint box: a false positive and a miss
        "c": answer("m2", [0, 0, 9, 9]),  # no boxes: a miss
    }
    score = colophons.evaluate({"a": boxes([0, 0, 9, 9]), "b": boxes([0, 0, 9, 9])}, answers)
    d = score.diagnostics
    assert score.higher_is_better is True
    assert score.value == d["f1"] == pytest.approx(0.4)
    assert d["precision"] == 0.5
    assert d["recall"] == pytest.approx(1 / 3)
    assert (d["pages"], d["colophons"], d["predictions"]) == (3, 3, 2)
    assert (d["true_positives"], d["false_positives"], d["misses"]) == (1, 1, 2)
    assert d["mean_iou"] == pytest.approx(1 / 3)


def test_extra_boxes_are_false_positives() -> None:
    score = colophons.evaluate(
        {"a": boxes([0, 0, 9, 9], [50, 50, 9, 9], [60, 60, 9, 9])}, {"a": answer("m1", [0, 0, 9, 9])}
    )
    assert (score.diagnostics["true_positives"], score.diagnostics["false_positives"]) == (1, 2)
    assert score.value == pytest.approx(2 / 4)


def test_no_predictions_at_all_score_0() -> None:
    score = colophons.evaluate({}, {"a": answer("m1", [0, 0, 9, 9])})
    assert score.value == 0.0
    assert score.diagnostics["precision"] == 0.0
    assert score.diagnostics["misses"] == 1


def test_the_thresholds() -> None:
    answers = {
        "p": answer("m1", [0, 0, 9, 9]),
        "q": answer("m1", [0, 0, 19, 9]),
        "r": answer("m1", [0, 0, 9, 9]),
    }
    predictions = {
        "p": boxes([0, 0, 9, 2]),  # 30 of 100 pixels: IoU 0.3
        "q": boxes([0, 0, 9, 9]),  # 100 of 200: IoU 0.5, found
        "r": boxes([0, 0, 9, 7]),  # 80 of 100: IoU 0.8
    }
    d = colophons.evaluate(predictions, answers).diagnostics
    assert d["f1"] == pytest.approx(2 / 3)
    assert d["f1_iou_0.25"] == pytest.approx(1.0)
    assert d["f1_iou_0.75"] == pytest.approx(1 / 3)
    assert d["mean_iou"] == pytest.approx((0.3 + 0.5 + 0.8) / 3)


def test_two_colophons_and_three_boxes_on_a_page() -> None:
    answers = {"a": answer("m1", [0, 0, 9, 9], [50, 0, 9, 9])}
    predictions = {"a": boxes([0, 50, 9, 9], [50, 0, 9, 7], [0, 0, 9, 9])}
    d = colophons.evaluate(predictions, answers).diagnostics
    assert (d["true_positives"], d["false_positives"], d["misses"]) == (2, 1, 0)
    assert d["mean_iou"] == pytest.approx((1.0 + 0.8) / 2)


def test_one_box_finds_one_colophon_only() -> None:
    # The box covers both colophons, half of its pixels each.
    answers = {"a": answer("m1", [0, 0, 9, 9], [10, 0, 9, 9])}
    d = colophons.evaluate({"a": boxes([0, 0, 19, 9])}, answers).diagnostics
    assert (d["true_positives"], d["false_positives"], d["misses"]) == (1, 0, 1)


# A colophon in two columns, each part 30 by 50 pixels (1,550 of the page's pixels, edges included).
LEFT, RIGHT = [0, 0, 30, 49], [60, 0, 30, 49]


@pytest.mark.parametrize("part", [LEFT, RIGHT])
def test_a_colophon_in_two_boxes_is_found_by_a_box_on_either_part(part: list[int]) -> None:
    d = colophons.evaluate({"a": boxes(part)}, {"a": answer_in_parts(LEFT, RIGHT)}).diagnostics
    assert (d["true_positives"], d["false_positives"], d["misses"]) == (1, 0, 0)
    assert d["mean_iou"] == 1.0


def test_a_colophons_iou_is_its_best_parts() -> None:
    # The top half of the left part (31 by 25 pixels of 31 by 50), and nothing of the right one.
    d = colophons.evaluate({"a": boxes([0, 0, 30, 24])}, {"a": answer_in_parts(LEFT, RIGHT)}).diagnostics
    assert d["mean_iou"] == 0.5
    assert (d["f1"], d["f1_iou_0.75"]) == (1.0, 0.0)


def test_a_box_around_both_parts_far_apart_misses_the_colophon() -> None:
    # Each part is 1,550 of the box's 4,550 pixels: an IoU of 0.34 with either.
    d = colophons.evaluate({"a": boxes([0, 0, 90, 49])}, {"a": answer_in_parts(LEFT, RIGHT)}).diagnostics
    assert (d["true_positives"], d["false_positives"], d["misses"]) == (0, 1, 1)
    assert d["f1_iou_0.25"] == 1.0
    assert d["mean_iou"] == pytest.approx(1550 / 4550)


def test_a_second_box_on_another_part_of_a_found_colophon_is_a_false_positive() -> None:
    d = colophons.evaluate({"a": boxes(LEFT, RIGHT)}, {"a": answer_in_parts(LEFT, RIGHT)}).diagnostics
    assert (d["true_positives"], d["false_positives"], d["misses"]) == (1, 1, 0)
    assert (d["precision"], d["recall"]) == (0.5, 1.0)
    assert d["f1"] == pytest.approx(2 / 3)


def test_by_manuscript() -> None:
    answers = {
        "a": answer("m2", [0, 0, 9, 9]),
        "b": answer("m1", [0, 0, 9, 9]),
        "c": answer("m1", [0, 0, 9, 9]),
    }
    d = colophons.evaluate({"a": boxes([0, 0, 9, 9]), "b": boxes([0, 0, 9, 9], [50, 50, 9, 9])}, answers).diagnostics
    assert list(d["by_manuscript"]) == ["m1", "m2"]
    assert d["by_manuscript"]["m1"] == {
        "pages": 2,
        "colophons": 2,
        "predictions": 2,
        "true_positives": 1,
        "recall": 0.5,
        "f1": 0.5,
    }
    assert d["by_manuscript"]["m2"]["f1"] == 1.0


def test_recall_by_feature() -> None:
    answers = {
        "a": answer("m1", [0, 0, 9, 9], features=[{"blank_space": "yes", "later_layer": "maybe"}]),
        "b": answer("m1", [0, 0, 9, 9], features=[{"blank_space": "no", "later_layer": "no"}]),
        "c": answer("m1", [0, 0, 9, 9], features=[{"blank_space": "yes", "later_layer": "no"}]),
    }
    d = colophons.evaluate({"a": boxes([0, 0, 9, 9])}, answers).diagnostics
    assert list(d["recall_by_feature"]) == ["blank_space", "later_layer"]
    assert d["recall_by_feature"]["blank_space"] == {
        "no": {"colophons": 1, "recall": 0.0},
        "yes": {"colophons": 2, "recall": 0.5},
    }
    assert d["recall_by_feature"]["later_layer"]["maybe"] == {"colophons": 1, "recall": 1.0}


def test_evaluate_refuses_pages_the_answers_lack() -> None:
    with pytest.raises(ValueError, match="'z' isn't one of the split's pages"):
        colophons.evaluate({"z": boxes([0, 0, 9, 9])}, {"a": answer("m1", [0, 0, 9, 9])})


def test_the_score_is_plain_data() -> None:
    score = colophons.evaluate({"a": boxes([0, 0, 9, 9])}, {"a": answer("m1", [0, 0, 9, 9])})
    assert isinstance(score, Score)
    assert json.loads(json.dumps(score.to_dict()))["value"] == 1.0


def test_the_public_diagnostics_are_the_overall_ones(task: Task) -> None:
    answers = colophons.answers(task.folder, "test", answers_file=task.answers_file)
    diagnostics = colophons.evaluate({"0005": boxes(lines_box(8, 9))}, answers).diagnostics
    assert set(colophons.PUBLIC_DIAGNOSTICS) < set(diagnostics)
    assert not {"by_manuscript", "recall_by_feature"} & set(colophons.PUBLIC_DIAGNOSTICS)
    assert all(isinstance(diagnostics[name], (int, float)) for name in colophons.PUBLIC_DIAGNOSTICS)
    assert set(colophons.LEADERBOARD_DIAGNOSTICS) <= set(colophons.PUBLIC_DIAGNOSTICS)


def test_the_score_on_the_synthetic_task(task: Task) -> None:
    answers = colophons.answers(task.folder, "test", answers_file=task.answers_file)
    predictions = {"0005": boxes(lines_box(8, 9)), "0006": boxes(lines_box(0, 1), lines_box(8, 9))}
    assert colophons.evaluate(predictions, answers).value == 1.0


# Checking a submission


PAGES = {"a": {"width": 100, "height": 100}}


@pytest.mark.parametrize(
    ("region", "problem"),
    [
        ({"rectangle": [0, 0, 9, 9]}, "not a box"),
        ([0, 0, 9, 9], "not a box"),
        ({"box": [0, 0, 9]}, "isn't four numbers"),
        ({"box": [0, 0, "9", 9]}, "isn't four numbers"),
        ({"box": [0, 0, float("nan"), 9]}, "isn't four numbers"),
        ({"box": [0, 0, 0, 9]}, "zero width or height"),
        ({"box": [0, 0, 9, 0]}, "zero width or height"),
        ({"box": [0, 0, -5, 9]}, "zero width or height"),
        ({"box": [100, 0, 10, 10]}, "entirely outside its page"),
    ],
)
def test_check_submission_names_each_problem(region: Any, problem: str) -> None:
    problems = colophons.check_submission({"a": [region]}, PAGES)
    assert len(problems) == 1
    assert problems[0].startswith("Page a, box 1: ")
    assert problem in problems[0]


@pytest.mark.parametrize(
    "region", [{"polygon": [[0, 0], [9, 0], [9, 9]]}, {"box": [0, 0, 9, 9], "polygon": [[0, 0], [9, 0], [9, 9]]}]
)
def test_a_polygon_is_refused_with_the_box_to_give(region: dict[str, Any]) -> None:
    assert colophons.check_submission({"a": [region]}, PAGES) == [
        'Page a, box 1: a polygon, which isn\'t scored: give a box, {"box": [x, y, w, h]}.'
    ]
    with pytest.raises(ValueError, match="a polygon"):
        colophons.evaluate({"a": [region]}, {"a": answer("m1", [0, 0, 9, 9])})


def test_check_submission_refuses_pages_the_split_lacks() -> None:
    assert colophons.check_submission({"b": boxes([0, 0, 9, 9])}, PAGES) == ["Page 'b' isn't one of the split's pages."]


def test_check_submission_refuses_other_shapes() -> None:
    assert "isn't a mapping" in colophons.check_submission([], PAGES)[0]
    assert "aren't a list" in colophons.check_submission({"a": {"box": [0, 0, 9, 9]}}, PAGES)[0]


def test_check_submission_refuses_more_than_20_boxes_a_page() -> None:
    assert colophons.MAX_REGIONS == 20
    assert colophons.check_submission({"a": boxes(*[[0, 0, 9, 9]] * 20)}, PAGES) == []
    assert colophons.check_submission({"a": boxes(*[[0, 0, 9, 9]] * 35)}, PAGES) == [
        "Page a: 35 boxes; at most 20 a page."
    ]
    with pytest.raises(ValueError, match="35 boxes; at most 20 a page"):
        colophons.evaluate({"a": boxes(*[[0, 0, 9, 9]] * 35)}, {"a": answer("m1", [0, 0, 9, 9])})


def test_valid_submissions_have_no_problems() -> None:
    assert colophons.check_submission({}, PAGES) == []
    assert colophons.check_submission({"a": []}, PAGES) == []
    assert colophons.check_submission({"a": [{"box": [-5, -5, 9.5, 9.5], "score": 0.3}]}, PAGES) == []


def test_check_submission_takes_the_pages_as_loaded(task: Task) -> None:
    pages = colophons.load(task.folder, "test")
    assert colophons.check_submission({"0005": boxes([0, 150, 100, 50])}, pages) == []
    assert colophons.check_submission({"0003": boxes([0, 150, 100, 50])}, pages) != []


# The baselines


def test_last_lines_boxes_the_last_lines() -> None:
    assert colophons.last_lines(page("0001", "m0001")) == boxes(lines_box(7, 9))
    assert colophons.last_lines(page("0001", "m0001"), n=1) == boxes(lines_box(9, 9))
    assert colophons.last_lines({"lines": []}) == []


def test_last_lines_uses_the_baseline_when_a_line_has_no_polygon() -> None:
    flat = {"text": "", "baseline": [[10, 50], [90, 50]], "polygon": []}
    assert colophons.last_lines({"lines": [flat]}, n=1) == boxes([10, 50, 80, 1])


@pytest.mark.parametrize(
    ("text", "folded"),
    [
        ("Explicit", "explicit"),
        ("Ex̾plicit", "explicit"),
        ("ſcripſit ꝑ manus", "scripsit p manus"),
        ("⁊ ꝓ ꝗ ꝙ ꝛ ꝰ ꝯ", "et p q q r us con"),
        ("Fínitꝰ ẽ", "finitus e"),
    ],
)
def test_fold(text: str, folded: str) -> None:
    assert colophons.fold(text) == folded


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Ex̾plicit liber", True),
        ("finitus est", True),
        ("Anno  domini m cccc", True),
        ("deo gracias. Amen.", True),
        ("sit amet tamen", False),
        ("infinitum", False),
        ("anno", False),
    ],
)
def test_colophon_words_are_whole_words(text: str, found: bool) -> None:
    assert colophons.has_colophon_word(text) is found


def test_keywords_boxes_the_run_of_lines_with_colophon_words() -> None:
    assert colophons.keywords(page("0001", "m0001")) == boxes(lines_box(8, 9))


def test_keywords_gives_a_box_per_run() -> None:
    texts = ["lorem", "explicit", "amen", "ipsum", "finis", "dolor", "sit", "scripsit"]
    record = {"lines": [line(index, text) for index, text in enumerate(texts)]}
    # A gap of one line closes a run.
    assert colophons.keywords(record) == boxes(lines_box(1, 2), lines_box(4, 4), lines_box(7, 7))


def test_keywords_falls_back_to_the_last_lines() -> None:
    record = {"lines": [line(index, text) for index, text in enumerate(TEXTS[:8])]}
    assert colophons.keywords(record) == colophons.last_lines(record) == boxes(lines_box(5, 7))


def test_predict_gives_every_page_in_the_submission_format(task: Task) -> None:
    pages = colophons.load(task.folder, "test")
    for method in colophons.BASELINES.values():
        predictions = colophons.predict(pages, method)
        assert list(predictions) == ["0005", "0006"]
        assert colophons.check_submission(predictions, pages) == []
