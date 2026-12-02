import json
from pathlib import Path

import pytest

import lorentz_toolkit
from lorentz_toolkit import cli
from synthetic import Task, lines_box


def test_the_command_line_shows_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert lorentz_toolkit.__version__ in capsys.readouterr().out


def test_validate_a_valid_folder(task: Task, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["validate", "colophons", str(task.folder), "--answers", str(task.answers_file)]) == 0
    assert capsys.readouterr().out == "valid\n"


def test_validate_lists_the_problems(task: Task, capsys: pytest.CaptureFixture[str]) -> None:
    (task.folder / "dev" / "images" / "0004.jpg").unlink()
    assert cli.main(["validate", "colophons", str(task.folder)]) == 1
    assert capsys.readouterr().out == "dev, page 0004: its image is missing.\n"


def test_baseline_writes_every_pages_predictions(task: Task, tmp_path: Path) -> None:
    output = tmp_path / "out" / "keywords.json"
    arguments = ["baseline", "colophons", str(task.folder), "--split", "test", "--method", "keywords"]
    assert cli.main([*arguments, "--output", str(output)]) == 0
    predictions = json.loads(output.read_text(encoding="utf-8"))
    assert predictions == {"0005": [{"box": lines_box(8, 9)}], "0006": [{"box": lines_box(8, 9)}]}


def test_evaluate_on_dev(task: Task, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    predictions = tmp_path / "dev.json"
    arguments = ["baseline", "colophons", str(task.folder), "--split", "dev", "--method", "keywords"]
    cli.main([*arguments, "--output", str(predictions)])
    capsys.readouterr()
    scores = tmp_path / "scores" / "dev.json"
    assert (
        cli.main(["evaluate", "colophons", str(predictions), "--folder", str(task.folder), "--json", str(scores)]) == 0
    )
    out = capsys.readouterr().out
    # The keywords find dev's first colophon (lines 8 and 9), and only half its second (lines 6 to 9): IoU 0.46.
    assert out.startswith("Colophons, F1 at IoU 0.5: 0.5000 (higher is better)\n")
    assert "2 pages, 2 colophons, 2 boxes: 1 found, 1 false positives, 1 missed" in out
    written = json.loads(scores.read_text(encoding="utf-8"))
    assert written["value"] == 0.5
    assert written["diagnostics"]["by_manuscript"]["m0002"]["recall"] == 1.0


def test_evaluate_on_test_with_the_answers(task: Task, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    predictions = tmp_path / "test.json"
    predictions.write_text(json.dumps({"0005": [{"box": lines_box(8, 9)}]}), encoding="utf-8")
    arguments = ["evaluate", "colophons", str(predictions), "--folder", str(task.folder)]
    assert cli.main([*arguments, "--answers", str(task.answers_file)]) == 0
    assert "3 colophons, 1 boxes: 1 found, 0 false positives, 2 missed" in capsys.readouterr().out


def test_evaluate_refuses_an_invalid_submission(task: Task, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    predictions = tmp_path / "test.json"
    predictions.write_text(json.dumps({"0005": [{"box": [0, 0, 0, 5]}]}), encoding="utf-8")
    assert cli.main(["evaluate", "colophons", str(predictions), "--folder", str(task.folder)]) == 1
    assert "Page '0005' isn't one of the split's pages." in capsys.readouterr().err


def test_evaluate_needs_the_answers_or_a_split_but_not_both(task: Task, tmp_path: Path) -> None:
    arguments = ["evaluate", "colophons", "p.json", "--folder", str(task.folder)]
    with pytest.raises(SystemExit):
        cli.main([*arguments, "--split", "dev", "--answers", str(task.answers_file)])
    with pytest.raises(SystemExit):
        cli.main([*arguments, "--split", "test"])


def test_baseline_names_the_tasks_baselines_when_the_method_isnt_one(
    task: Task, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = ["baseline", "colophons", str(task.folder), "--split", "dev", "--method", "rubrics"]
    assert cli.main([*arguments, "--output", str(tmp_path / "p.json")]) == 2
    assert capsys.readouterr().err == (
        "The task colophons has no baseline 'rubrics'; its baselines: last-lines, keywords.\n"
    )


def test_the_beginnings_baseline_and_score_on_dev(
    beginnings_task: Task, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "dev.json"
    arguments = ["baseline", "beginnings", str(beginnings_task.folder), "--split", "dev", "--method", "incipits"]
    assert cli.main([*arguments, "--output", str(output)]) == 0
    capsys.readouterr()
    assert cli.main(["evaluate", "beginnings", str(output), "--folder", str(beginnings_task.folder)]) == 0
    assert capsys.readouterr().out.splitlines()[:2] == [
        "Beginnings — identification, F1: 0.6667 (higher is better)",
        "Beginnings — linking, F1: 0.6667 (higher is better)",
    ]


def test_the_decorations_baseline_and_score_on_dev(
    decorations_task: Task, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "dev.json"
    arguments = ["baseline", "decorations", str(decorations_task.folder), "--split", "dev", "--method", "random"]
    assert cli.main([*arguments, "--output", str(output)]) == 0
    assert capsys.readouterr().out == f"2 items' predictions written to {output}\n"
    assert cli.main(["evaluate", "decorations", str(output), "--folder", str(decorations_task.folder)]) == 0
    assert capsys.readouterr().out.startswith("Decorations — location, Page accuracy: ")
