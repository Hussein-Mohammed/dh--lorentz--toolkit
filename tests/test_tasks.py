from types import ModuleType

import pytest

from lorentz_toolkit.tasks import TASKS, Leaderboard, Score, leaderboard_lines


@pytest.mark.parametrize("module", TASKS.values(), ids=list(TASKS))
def test_every_leaderboards_score_and_columns_are_public(module: ModuleType) -> None:
    boards = module.LEADERBOARDS
    assert boards and boards[0].score == "value"
    assert len({board.id for board in boards}) == len(boards)
    for board in boards:
        shown = [] if board.score == "value" else [board.score]
        assert set(shown + [name for name, _ in board.columns]) <= set(module.PUBLIC_DIAGNOSTICS), board.id


def test_ids_are_unique_across_the_tasks() -> None:
    ids = [board.id for module in TASKS.values() for board in module.LEADERBOARDS]
    assert len(set(ids)) == len(ids)


def test_a_leaderboards_value_is_the_scores_or_a_diagnostics() -> None:
    first = Leaderboard("a", "A", "f1", "value", "F1")
    second = Leaderboard("b", "B", "links_f1", "links_f1", "F1", higher_is_better=False)
    score = Score(0.5, True, {"links_f1": 0.25})
    assert first.value(score.to_dict()) == 0.5
    assert second.value(score.to_dict()) == 0.25
    assert leaderboard_lines([first, second], score) == [
        "A, F1: 0.5000 (higher is better)",
        "B, F1: 0.2500 (lower is better)",
    ]
