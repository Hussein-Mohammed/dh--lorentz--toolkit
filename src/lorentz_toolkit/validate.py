"""A task's folder checked against the format the tasks share, and its test answers when given.

The format: `<task>/` with `README.md`, `task.json`, `train`, `dev` and `test` (test without its answers) and
`sample_submission.json`; the test answers apart, in a file of their own. What each split holds is the task's own,
checked by the task's module.
"""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from lorentz_toolkit.tasks import SPLITS, TASKS

logger = logging.getLogger(__name__)

TASK_KEYS = ("name", "version", "metric", "higher_is_better", "splits")


def validate(task: str, folder: str | Path, answers_file: str | Path | None = None) -> list[str]:
    """The folder's problems, as sentences; an empty list when it's valid."""
    if task not in TASKS:
        raise ValueError(f"No task named {task!r}; the tasks are {', '.join(sorted(TASKS))}.")
    module = TASKS[task]
    folder = Path(folder)
    description = _read_json(folder / "task.json")
    problems = _check_description(description, module)

    # Only the ids are kept, and test's pages: a split's lines take far more memory than its file.
    ids: Counter[str] = Counter()
    test: list[dict[str, Any]] | None = None
    for split in SPLITS:
        if not (folder / split).is_dir():
            problems.append(f"The split {split!r} is missing.")
            continue
        try:
            pages = module.load(folder, split)
        except (OSError, ValueError) as error:
            problems.append(f"{split}: its pages can't be read ({error}).")
            continue
        ids.update(page["id"] for page in pages if "id" in page)
        if split == "test":
            test = pages
        for number, page in enumerate(pages, start=1):
            name = f"page {page['id']}" if "id" in page else f"record {number}"
            problems.extend(f"{split}, {name}: {problem}." for problem in module.check_page(page, split))
        logger.info("Checked %s: %d pages.", split, len(pages))
        if isinstance(description, dict) and isinstance(description.get("splits"), dict):
            expected = description["splits"].get(split)
            if expected != len(pages):
                problems.append(f"task.json gives {split} {expected} pages; it has {len(pages)}.")

    problems.extend(f"{count} pages have the id {page_id!r}." for page_id, count in sorted(ids.items()) if count > 1)

    sample = _read_json(folder / "sample_submission.json")
    if sample is None:
        problems.append("sample_submission.json is missing or isn't JSON.")
    elif test is not None:
        problems.extend(f"sample_submission.json: {problem}" for problem in module.check_submission(sample, test))

    if answers_file is not None and test is not None:
        problems.extend(_check_answers(module, folder, answers_file, test))
    return problems


def _check_description(description: Any, module: Any) -> list[str]:
    if description is None:
        return ["task.json is missing or isn't JSON."]
    if not isinstance(description, dict):
        return ["task.json isn't a JSON object."]
    problems = [f"task.json has no {key!r}." for key in TASK_KEYS if key not in description]
    if "name" in description and description["name"] != module.NAME:
        problems.append(f"task.json names the task {description['name']!r}, not {module.NAME!r}.")
    if "metric" in description and description["metric"] != module.METRIC:
        problems.append(f"task.json names the metric {description['metric']!r}, not {module.METRIC!r}.")
    return problems


def _check_answers(module: Any, folder: Path, answers_file: str | Path, test: list[dict[str, Any]]) -> list[str]:
    try:
        answers = module.answers(folder, "test", answers_file=answers_file)
    except (OSError, ValueError, KeyError) as error:
        return [f"The answers can't be read ({type(error).__name__}: {error})."]
    test_ids = {page["id"] for page in test if "id" in page}
    problems = []
    missing = sorted(test_ids - set(answers))
    if missing:
        problems.append(f"The answers lack {len(missing)} test pages: {_some(missing)}.")
    extra = sorted(set(answers) - test_ids)
    if extra:
        problems.append(f"The answers have {len(extra)} pages that aren't test's: {_some(extra)}.")
    problems.extend(f"The answers: {problem}" for problem in module.check_answers(answers, test))
    return problems


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _some(ids: list[str], limit: int = 5) -> str:
    return ", ".join(ids[:limit]) + (", …" if len(ids) > limit else "")
