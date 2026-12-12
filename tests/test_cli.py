import pytest

from mtmk import cli


def test_help_lists_commands(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    for cmd in ("check-data", "build", "run", "aggregate", "reliability", "export", "report", "all"):
        assert cmd in out


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        cli._tasks(["E9"])


def test_default_is_every_task():
    assert "E1" in cli._tasks([]) and "ECG12" in cli._tasks([])
