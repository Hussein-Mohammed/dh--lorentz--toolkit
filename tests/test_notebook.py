import ast
import json
from pathlib import Path
from typing import Any

import pytest

NOTEBOOKS = Path(__file__).parent.parent / "notebooks"
# Each task's notebook: the synthetic task it runs on (a fixture), test's ids, and the baselines it may pick.
CASES = {
    "colophons": ("task", ["0005", "0006"], ("last-lines", "keywords")),
    "beginnings": ("beginnings_task", ["0004", "0005"], ("rubrics", "incipits")),
    "decorations": ("decorations_task", ["0003", "0004", "0005"], ("random",)),
}
# What a notebook prints of its synthetic task's data, where a field was renamed in the real one.
PRINTED = {"decorations": "dimensions: height 80 mm, width 60 mm"}


def cells(name: str, kind: str) -> list[dict[str, Any]]:
    notebook = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == kind]


def test_every_task_has_its_notebook() -> None:
    assert sorted(path.stem for path in NOTEBOOKS.glob("*.ipynb")) == sorted(CASES)


@pytest.mark.parametrize("name", CASES)
def test_the_notebook_is_valid_json_without_outputs(name: str) -> None:
    notebook = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert all(cell["outputs"] == [] and cell["execution_count"] is None for cell in cells(name, "code"))


@pytest.mark.parametrize("name", CASES)
def test_every_code_cell_parses(name: str) -> None:
    for cell in cells(name, "code"):
        ast.parse("".join(cell["source"]))


@pytest.mark.parametrize("name", CASES)
def test_the_notebook_runs_on_a_task(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Its cells, the install and submit cells left out, with the task's folder set after the cell that names it."""
    fixture, test_ids, baselines = CASES[name]
    folder = request.getfixturevalue(fixture).folder
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, Any] = {}
    for cell in cells(name, "code"):
        tags = cell["metadata"].get("tags", [])
        if "install" in tags or "submit" in tags:
            continue
        exec(compile("".join(cell["source"]), f"cell {cell['id']}", "exec"), namespace)
        if "parameters" in tags:
            namespace["FOLDER"] = str(folder)
    predictions = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
    assert list(predictions) == test_ids
    assert namespace["best"] in baselines
    assert PRINTED.get(name, "") in capsys.readouterr().out


@pytest.mark.parametrize("name", CASES)
def test_the_last_cell_submits_test_predictions_as_the_team(name: str) -> None:
    last = cells(name, "code")[-1]
    assert last["metadata"]["tags"] == ["submit"]
    calls = [node for node in ast.walk(ast.parse("".join(last["source"]))) if isinstance(node, ast.Call)]
    (call,) = [node for node in calls if getattr(node.func, "id", None) == "submit"]
    assert [ast.unparse(argument) for argument in call.args] == ["predictions"]
    assert {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords} == {
        "team": "TEAM",
        "task": repr(name),
        "description": "f'Baseline: {best}'",
    }
    parameters = next(cell for cell in cells(name, "code") if "parameters" in cell["metadata"].get("tags", []))
    assert 'TEAM = "your team"' in "".join(parameters["source"])
