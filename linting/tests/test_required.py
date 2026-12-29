from pathlib import Path
import subprocess

import pytest

from linting import required


@pytest.mark.parametrize(("codes", "expected"), [((0, 0, 0, 0, 0), 0), ((1, 0, 0, 0, 0), 1), ((0, 0, 0, 0, 1), 1)])
def test_every_required_check_runs_and_any_can_fail(monkeypatch, codes, expected):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, codes[len(calls) - 1])
    monkeypatch.setattr(required.subprocess, "run", run)
    assert required.main() == expected
    assert len(calls) == 5
    assert "ruff" in calls[0]
    assert Path(calls[2][-1]) == required.HERE / "structure" / "check.py"
    assert Path(calls[3][-1]) == required.HERE / "folder_readmes.py"
    assert Path(calls[4][-1]) == required.HERE / "repository_layout.py"
