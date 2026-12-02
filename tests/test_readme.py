import json
import re
from pathlib import Path

import pytest

README = Path(__file__).parent.parent / "README.md"
# Each task's section: the synthetic task its example runs on (a fixture), what it prints first, and test's ids.
CASES = {
    "Colophons": ("task", "Colophons, F1 at IoU 0.5: ", ["0005", "0006"]),
    "Beginnings": ("beginnings_task", "Beginnings — identification, F1: ", ["0004", "0005"]),
    "Decorations": ("decorations_task", "Decorations — location, Page accuracy: ", ["0003", "0004", "0005"]),
}


def example(section: str) -> str:
    """The Python example of the README's section `Task "<section>"`."""
    text = README.read_text(encoding="utf-8")
    body = re.search(rf'^## Task "{section}"\n(.*?)(?=^## )', text, flags=re.DOTALL | re.MULTILINE).group(1)
    (code,) = re.findall(r"```python\n(.*?)```", body, flags=re.DOTALL)
    return code


def test_every_task_has_its_section() -> None:
    assert re.findall(r'^## Task "(\w+)"', README.read_text(encoding="utf-8"), flags=re.MULTILINE) == list(CASES)


@pytest.mark.parametrize("section", CASES)
def test_the_readmes_example_runs(
    section: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], request: pytest.FixtureRequest
) -> None:
    fixture, printed, test_ids = CASES[section]
    # The synthetic task's folder has the task's name, as in the example.
    monkeypatch.chdir(request.getfixturevalue(fixture).folder.parent)
    exec(compile(example(section), "README.md", "exec"), {})
    assert capsys.readouterr().out.startswith(printed)
    assert list(json.loads(Path("predictions.json").read_text(encoding="utf-8"))) == test_ids
