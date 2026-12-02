"""The workshop's tasks, one module each, with the same few functions: `load`, `answers`, `check_submission`,
`evaluate`, `summary`, `predict`, its baselines by name from `baselines(folder)`, and `check_page`, `check_answers`
and optionally `check_folder` for the validator. For the leaderboards, each names its `TITLE`, its `LEADERBOARDS`
(one per subtask, each ranking every run of the task by one score), the diagnostics participants see of a test score
(`PUBLIC_DIAGNOSTICS`), and the files the scoring service needs beside test's answers (`SCORING_FILES`)."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from types import ModuleType
from typing import Any

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Score:
    """A submission's score on a task: the first leaderboard's value, whether higher is better, and the
    diagnostics."""

    value: float
    higher_is_better: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The score as plain data, for JSON."""
        return asdict(self)


@dataclass(frozen=True)
class Leaderboard:
    """One of a task's leaderboards: a tab on the scoring service's page, ranking every run of the task.

    `id` is the tab's address and its key in the JSON; `title` what the page shows; `metric` the name the task's
    `task.json` gives it; `score` what it ranks by, `"value"` (the `Score`'s value, for a task's first leaderboard) or
    a diagnostic's name; `label` the score's column heading; `columns` the `(diagnostic, heading)` pairs shown beside
    it.
    """

    id: str
    title: str
    metric: str
    score: str
    label: str
    columns: tuple[tuple[str, str], ...] = ()
    higher_is_better: bool = True

    def value(self, score: Mapping[str, Any]) -> Any:
        """The leaderboard's score of a run, from its score as `Score.to_dict` gives it."""
        return score["value"] if self.score == "value" else score["diagnostics"][self.score]


def leaderboard_lines(leaderboards: Sequence[Leaderboard], score: Score) -> list[str]:
    """A line per leaderboard: its title, its label and the run's score on it."""
    plain = {"value": score.value, "diagnostics": score.diagnostics}
    lines = []
    for board in leaderboards:
        better = "higher" if board.higher_is_better else "lower"
        lines.append(f"{board.title}, {board.label}: {board.value(plain):.4f} ({better} is better)")
    return lines


# Imported after what the tasks use.
from lorentz_toolkit.tasks import beginnings, colophons, decorations  # noqa: E402

TASKS: dict[str, ModuleType] = {module.NAME: module for module in (colophons, beginnings, decorations)}
