"""The detached NWB build after a run: fast teardown, this interpreter, and a log."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import mesofield.devices.mocks  # noqa: F401
from mesofield.base import Procedure, spawn_nwb_build

REPO_ROOT = Path(__file__).resolve().parents[1]


def _procedure(hardware_yaml, experiment_json, tmp_path) -> Procedure:
    return Procedure(
        hardware=str(hardware_yaml(camera=True)),
        config=str(experiment_json(build_nwb=True)),
        experiment_directory=str(tmp_path / "out"),
    )


def test_cleanup_returns_while_the_nwb_builds_in_the_background(
    hardware_yaml, experiment_json, tmp_path, monkeypatch
):
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    # A shell without the environment's directories on PATH, as when conda is deactivated.
    monkeypatch.setenv("PATH", r"C:\Windows\System32")
    proc = _procedure(hardware_yaml, experiment_json, tmp_path)
    proc.run()
    time.sleep(0.3)

    started = time.monotonic()
    proc.cleanup()
    assert time.monotonic() - started < 1.0
    assert proc.nwb_build is not None

    assert proc.nwb_build.wait(timeout=120) == 0
    session = proc.manifest_path.parent
    assert list(session.glob("*.nwb")), (session / "nwb_build.log").read_text()
    assert "Wrote" in (session / "nwb_build.log").read_text(encoding="utf-8")


def test_a_failing_child_leaves_its_traceback_in_the_log(tmp_path, monkeypatch):
    broken = tmp_path / "shadow" / "mesofield"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text('raise ImportError("forced for the test")\n')
    monkeypatch.setenv("PYTHONPATH", str(broken.parent))
    session = tmp_path / "session"
    session.mkdir()

    child = spawn_nwb_build(session / "manifest.json")
    assert child.wait(timeout=60) != 0
    assert "ImportError: forced for the test" in (session / "nwb_build.log").read_text(encoding="utf-8")
