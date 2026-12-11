"""mesofield synth: a deterministic session the NWB builder accepts, with its truth beside it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from pynwb import NWBHDF5IO

from mesofield import synth
from mesofield.cli import cli
from mesofield.data import contract, nwb

SHORT = dict(duration_s=16.0)


def _hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    (made,) = synth.synthesize(root, seed=3, sessions=1, **SHORT)
    return root, made


def test_same_seed_same_bytes(tmp_path):
    synth.synthesize(tmp_path / "a", seed=3, sessions=1, **SHORT)
    synth.synthesize(tmp_path / "b", seed=3, sessions=1, **SHORT)
    assert _hashes(tmp_path / "a") == _hashes(tmp_path / "b")


def test_other_seed_other_bytes(tmp_path):
    synth.synthesize(tmp_path / "a", seed=3, sessions=1, **SHORT)
    synth.synthesize(tmp_path / "b", seed=4, sessions=1, **SHORT)
    assert _hashes(tmp_path / "a") != _hashes(tmp_path / "b")


def test_builder_accepts_it_without_advisories(session):
    _, made = session
    report = nwb.check(made.session_dir)
    assert report.fatal == []
    assert report.advisory == []


def test_built_frame_times_match_the_truth(session, tmp_path):
    root, made = session
    out = nwb.build(made.session_dir)
    truth = json.loads(made.truth.read_text())
    with NWBHDF5IO(str(out), "r") as io:
        stamps = io.read().acquisition["meso"].timestamps[:]
    expected = np.load(made.truth.parent / truth["frame_times"])
    assert stamps.shape == expected.shape
    assert np.max(np.abs(stamps - expected)) < 0.010           # NI counter polled every 10 ms


def test_truth_lists_the_regions_and_the_lag(session):
    _, made = session
    truth = json.loads(made.truth.read_text())
    assert truth["response_lag_s"] == 0.25
    labels = np.load(made.labels)
    assert set(np.unique(labels)) == {0, 1, 2}


def test_cli_synth_then_describe(tmp_path):
    runner = CliRunner()
    result = runner.invoke(cli, ["synth", str(tmp_path / "exp"), "--sessions", "2", "--duration", "16"])
    assert result.exit_code == 0, result.output
    sessions = sorted((tmp_path / "exp" / "data").rglob("manifest.json"))
    assert len(sessions) == 2
    result = runner.invoke(cli, ["describe", str(sessions[0].parent)])
    assert result.exit_code == 0, result.output
    assert len(result.output.strip().splitlines()) <= 40
    result = runner.invoke(cli, ["describe", str(tmp_path / "exp"), "--json"])
    assert json.loads(result.output)["kind"] == "experiment"


@pytest.mark.parametrize("version, ok", [("1.0.0", True), ("1.2.0", True), ("1.9.3", True),
                                         ("0.4.0", False), ("2.0.0", False)])
def test_contract_accepts_the_same_major(version, ok):
    assert contract.accepts(version) is ok


def test_another_major_is_fatal_and_names_the_fix(session, tmp_path):
    import shutil

    _, made = session
    copy = Path(shutil.copytree(made.session_dir, tmp_path / "ses"))
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["schema_version"] = "0.4.0"
    (copy / "manifest.json").write_text(json.dumps(manifest))
    report = nwb.check(copy)
    assert any(contract.MIGRATE_COMMAND in line for line in report.fatal)
