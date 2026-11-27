import pytest

import lorentz_toolkit
from lorentz_toolkit import cli


def test_the_command_line_shows_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert lorentz_toolkit.__version__ in capsys.readouterr().out
