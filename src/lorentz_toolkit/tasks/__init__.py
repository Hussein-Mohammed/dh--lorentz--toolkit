"""The workshop's tasks, one module each, with the same few functions: `load`, `answers`, `check_submission`,
`evaluate`, `summary`, `predict`, `check_page` and `check_answers` for the validator, and its baselines in
`BASELINES`. For the leaderboard, each names its `TITLE`, its headline (`HEADLINE`), the diagnostics participants see
of a test score (`PUBLIC_DIAGNOSTICS`) and those the leaderboard shows beside the headline
(`LEADERBOARD_DIAGNOSTICS`)."""

from dataclasses import asdict, dataclass, field
from types import ModuleType
from typing import Any

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Score:
    """A submission's score on a task: the headline value, whether higher is better, and the diagnostics."""

    value: float
    higher_is_better: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The score as plain data, for JSON."""
        return asdict(self)


# Imported after `Score` and `SPLITS`, which the tasks use.
from lorentz_toolkit.tasks import colophons  # noqa: E402

TASKS: dict[str, ModuleType] = {colophons.NAME: colophons}
