from pathlib import Path

import pytest

from synthetic import Task, make_beginnings, make_task


@pytest.fixture
def task(tmp_path: Path) -> Task:
    """A small synthetic colophon task in a temporary folder."""
    return make_task(tmp_path)


@pytest.fixture
def beginnings_task(tmp_path: Path) -> Task:
    """A small synthetic beginnings task in a temporary folder."""
    return make_beginnings(tmp_path)
