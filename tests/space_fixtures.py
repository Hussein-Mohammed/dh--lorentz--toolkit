"""A scoring service over a local store holding the synthetic task's test answers, with a clock the tests set."""

import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from synthetic import lines_box, make_beginnings, make_decorations, make_task

CLOSES = datetime(2026, 12, 11, 23, 59, tzinfo=timezone(timedelta(hours=1)))
PERFECT = {"0005": [{"box": lines_box(8, 9)}], "0006": [{"box": lines_box(0, 1)}, {"box": lines_box(8, 9)}]}
HALF = {"0006": [{"box": lines_box(0, 1)}]}  # one colophon of three found, by the one box: F1 0.5


@dataclass
class Clock:
    time: datetime = datetime(2026, 12, 7, 10, 15, 30, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.time

    def advance(self, seconds: float = 60) -> None:
        self.time += timedelta(seconds=seconds)


def store_folder(root: Path) -> Path:
    """A store's folder holding the synthetic task's test answers."""
    task = make_task(root / "task")
    folder = root / "store"
    (folder / "answers" / "colophons").mkdir(parents=True)
    shutil.copy(task.answers_file, folder / "answers" / "colophons" / "test.jsonl")
    return folder


def body(predictions: Any = None, team: Any = "Scriptorium", task: Any = "colophons", **more: Any) -> dict[str, Any]:
    return {"task": task, "team": team, "predictions": PERFECT if predictions is None else predictions, **more}


def add_beginnings(root: Path, folder: Path) -> None:
    """The synthetic beginnings task's test answers in the store's folder, with the inventory beside them."""
    task = make_beginnings(root / "beginnings-task")
    (folder / "answers" / "beginnings").mkdir(parents=True)
    shutil.copy(task.answers_file, folder / "answers" / "beginnings" / "test.jsonl")
    shutil.copy(task.folder / "inventory.jsonl", folder / "answers" / "beginnings" / "inventory.jsonl")


def add_decorations(root: Path, folder: Path) -> None:
    """The synthetic decorations task's test answers in the store's folder, with test's pages beside them."""
    task = make_decorations(root / "decorations-task")
    (folder / "answers" / "decorations").mkdir(parents=True)
    shutil.copy(task.answers_file, folder / "answers" / "decorations" / "test.jsonl")
    shutil.copy(task.folder / "test" / "metadata.jsonl", folder / "answers" / "decorations" / "pages.jsonl")
