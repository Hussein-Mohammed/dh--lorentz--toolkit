from pathlib import Path

import pytest

from synthetic import Task, make_task


@pytest.fixture
def task(tmp_path: Path) -> Task:
    """A small synthetic colophon task in a temporary folder."""
    return make_task(tmp_path)
