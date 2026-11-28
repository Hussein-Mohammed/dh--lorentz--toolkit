import ast
import json
from pathlib import Path
from typing import Any

import pytest

from synthetic import Task

NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "colophons.ipynb"


def cells(kind: str) -> list[dict[str, Any]]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == kind]


def test_the_notebook_is_valid_json_without_outputs() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert all(cell["outputs"] == [] and cell["execution_count"] is None for cell in cells("code"))


def test_every_code_cell_parses() -> None:
    for cell in cells("code"):
        ast.parse("".join(cell["source"]))


def test_the_notebook_runs_on_a_task(task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its cells, the install and submit cells left out, with the task's folder set after the cell that names it."""
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, Any] = {}
    for cell in cells("code"):
        tags = cell["metadata"].get("tags", [])
        if "install" in tags or "submit" in tags:
            continue
        exec(compile("".join(cell["source"]), f"cell {cell['id']}", "exec"), namespace)
        if "parameters" in tags:
            namespace["FOLDER"] = str(task.folder)
    predictions = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
    assert list(predictions) == ["0005", "0006"]
    assert namespace["best"] in ("last-lines", "keywords")


def test_the_last_cell_submits_test_predictions_as_the_team() -> None:
    last = cells("code")[-1]
    assert last["metadata"]["tags"] == ["submit"]
    calls = [node for node in ast.walk(ast.parse("".join(last["source"]))) if isinstance(node, ast.Call)]
    (call,) = [node for node in calls if getattr(node.func, "id", None) == "submit"]
    assert [ast.unparse(argument) for argument in call.args] == ["predictions"]
    assert {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords} == {
        "team": "TEAM",
        "task": "'colophons'",
        "description": "f'Baseline: {best}'",
    }
    parameters = next(cell for cell in cells("code") if "parameters" in cell["metadata"].get("tags", []))
    assert 'TEAM = "your team"' in "".join(parameters["source"])
