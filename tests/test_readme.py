import json
import re
from pathlib import Path

import pytest

from synthetic import Task

README = Path(__file__).parent.parent / "README.md"


def test_the_readmes_example_runs(
    task: Task, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The synthetic task's folder is `colophons/`, as in the example.
    monkeypatch.chdir(task.folder.parent)
    (example,) = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL)
    exec(compile(example, "README.md", "exec"), {})
    assert capsys.readouterr().out.startswith("Colophons, F1 at IoU 0.5: ")
    assert list(json.loads(Path("predictions.json").read_text(encoding="utf-8"))) == ["0005", "0006"]
