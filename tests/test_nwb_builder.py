"""NWB builder: contract checks, one timeline, advisories in the file, purity, atomicity."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO

import mesofield.devices.mocks  # noqa: F401
from mesofield.base import Procedure
from mesofield.data import contract, nwb

REPO_ROOT = Path(__file__).resolve().parents[1]

RIG = """\
memory_buffer_size: 1000

camera:
  type: mock_camera
  primary: true
  width: 16
  height: 12
  frame_interval_ms: 20
  frame_ttl:
    counter: ttl
    pulses_per_frame: 1
  output:
    suffix: meso
    file_type: ome.tiff
    bids_type: func

ttl:
  type: mock_ttl_counter
  camera: camera
  pulses_per_frame: 1
  poll_interval: 0.01
  output:
    suffix: nidaq
    file_type: csv
    bids_type: beh

treadmill:
  type: mock_treadmill
  sample_interval_ms: 10
  output:
    suffix: treadmill
    file_type: csv
    bids_type: beh
"""


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    root = tmp_path_factory.mktemp("nwb")
    (root / "hardware.yaml").write_text(RIG)
    (root / "experiment.json").write_text(json.dumps({
        "Configuration": {"experimenter": "tester", "protocol": "NWBTEST", "duration": 2},
        "Subjects": {"SUBJ1": {
            "session": "01", "task": "wf", "sex": "F", "genotype": "wt",
            "species": "Mus musculus", "DOB": "2024-01-01",
        }},
    }))
    proc = Procedure(
        hardware=str(root / "hardware.yaml"),
        config=str(root / "experiment.json"),
        experiment_directory=str(root / "out"),
    )
    assert proc.run_until_finished(timeout=20)
    return next((root / "out").rglob("manifest.json")).parent


@pytest.fixture(scope="module")
def built(session):
    return nwb.build(session)


def _copy(session: Path, tmp_path: Path) -> Path:
    ignore = shutil.ignore_patterns("*.nwb", "*_aligned_timestamps.csv")
    return Path(shutil.copytree(session, tmp_path / session.name, ignore=ignore))


def _manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text())


def _producer(root: Path, device_id: str) -> dict:
    return next(p for p in _manifest(root)["producers"] if p["device_id"] == device_id)


def test_mock_session_passes_check(session):
    report = nwb.check(session)
    assert report.fatal == []


def test_frames_land_on_the_counter_timeline(session, built):
    camera = _producer(session, "camera")
    records = json.loads((session / camera["metadata_path"]).read_text())["p0"]
    with NWBHDF5IO(str(built), "r") as io:
        f = io.read()
        frames = f.acquisition["camera"]
        assert list(frames.external_file[:]) == [camera["output_path"]]
        timestamps = frames.timestamps[:]
        assert len(timestamps) == len(records)
        assert timestamps[0] == pytest.approx(0.0, abs=1e-9)  # t0 is frame 0's first edge
        assert np.all(np.diff(timestamps) >= 0)
        provenance = json.loads(f.scratch["provenance"].data)
        assert provenance["session_t0_tier"] == "first_frame_edge"
        assert provenance["raw_format"] == contract.RAW_FORMAT
        timing = f.processing["timing"]
        assert {"camera_clock_delta", "camera_receipt_latency", "treadmill_clock_delta"} <= set(timing.data_interfaces)
        assert "ppm" in timing["treadmill_clock_delta"].comments
        assert {"treadmill_speed", "treadmill_distance", "ttl_edge_count"} <= set(f.acquisition)
        assert f.subject.species == "Mus musculus"


def test_session_skeleton_and_daq_events(session, built):
    with NWBHDF5IO(str(built), "r") as io:
        f = io.read()
        trigger = f.acquisition["ttl_start_trigger"]
        assert len(trigger.timestamps) == 1
        provenance = json.loads(f.scratch["provenance"].data)
        assert provenance["trigger_to_first_edge_s"] == pytest.approx(-trigger.timestamps[0])
        config = f.scratch["experiment_configuration"].to_dataframe()
        assert dict(zip(config["parameter"], config["value"]))["species"] == "Mus musculus"
        timing = f.processing["timing"]
        assert (timing["dataqueue_latency"].data[:] >= 0).all()
        assert (timing["ttl_read_duration"].data[:] >= 0).all()


def test_aligned_timestamps_csv_repeats_the_nwb_timeline(built):
    table = pd.read_csv(nwb.aligned_timestamps_path(built))
    series = {"camera": "camera", "treadmill": "treadmill_speed", "ttl_edge_count": "ttl_edge_count"}
    assert set(table["stream"]) == set(series)
    with NWBHDF5IO(str(built), "r") as io:
        f = io.read()
        for stream, name in series.items():
            rows = table[table["stream"] == stream]
            assert list(rows["index"]) == list(range(len(rows)))
            np.testing.assert_allclose(rows["time_s"], f.acquisition[name].timestamps[:], atol=1e-6)


def test_built_file_has_no_nwbinspector_errors(built):
    from nwbinspector import Importance, inspect_nwbfile

    blocking = {Importance.ERROR, Importance.CRITICAL, Importance.PYNWB_VALIDATION}
    problems = [m for m in inspect_nwbfile(nwbfile_path=built) if m.importance in blocking]
    assert problems == [], problems


def test_missing_declared_file_is_fatal(session, tmp_path):
    copy = _copy(session, tmp_path)
    (copy / _producer(copy, "camera")["output_path"]).unlink()
    report = nwb.check(copy)
    assert any("does not exist" in m for m in report.fatal), report.fatal
    with pytest.raises(nwb.BuildRefused):
        nwb.build(copy)


@pytest.mark.parametrize("forge, expected", [
    (lambda m: m.update(schema_version="9.9.9"), "schema_version"),
    (lambda m: m["extra"].pop(contract.EXTRA_KEY), "legacy"),
])
def test_unsupported_manifests_point_at_the_migration_tool(session, tmp_path, forge, expected):
    copy = _copy(session, tmp_path)
    manifest = _manifest(copy)
    forge(manifest)
    (copy / "manifest.json").write_text(json.dumps(manifest))
    (fatal,) = nwb.check(copy).fatal
    assert expected in fatal and contract.MIGRATE_COMMAND in fatal


def test_unmapped_stream_is_fatal(session, tmp_path):
    copy = _copy(session, tmp_path)
    manifest = _manifest(copy)
    manifest["producers"][0]["data_type"] = "mystery"
    (copy / "manifest.json").write_text(json.dumps(manifest))
    assert any("no NWB mapping" in m for m in nwb.check(copy).fatal)


def test_edge_count_far_from_frames_is_fatal(session, tmp_path):
    copy = _copy(session, tmp_path)
    csv_path = copy / _producer(copy, "ttl")["output_path"]
    table = pd.read_csv(csv_path)
    table["count"] //= 2
    table.to_csv(csv_path, index=False)
    assert any("have no exposure edge" in m for m in nwb.check(copy).fatal)


def test_idle_edges_around_the_recording_do_not_move_frames(session, built, tmp_path):
    copy = _copy(session, tmp_path)
    csv_path = copy / _producer(copy, "ttl")["output_path"]
    table = pd.read_csv(csv_path)
    pre, post, period = 7, 5, 0.02  # a free-running camera pulsing before and after the run
    head = pd.concat([table.iloc[[0]]] * (pre + 1), ignore_index=True)
    head["t_read_pre"] = head["t_read_post"] = table["t_read_pre"].iloc[0] - period * np.arange(pre + 1, 0, -1)
    head["count"] = np.arange(pre + 1)
    tail = pd.concat([table.iloc[[-1]]] * post, ignore_index=True)
    tail["t_read_pre"] = tail["t_read_post"] = table["t_read_post"].iloc[-1] + period * np.arange(1, post + 1)
    tail["count"] = table["count"].iloc[-1] + pre + np.arange(1, post + 1)
    table["count"] += pre
    pd.concat([head, table, tail], ignore_index=True).to_csv(csv_path, index=False)

    out = nwb.build(copy)
    with NWBHDF5IO(str(built), "r") as io:
        expected = io.read().acquisition["camera"].timestamps[:]
    with NWBHDF5IO(str(out), "r") as io:
        f = io.read()
        ttl = json.loads(f.scratch["provenance"].data)["frame_ttl"]["camera"]
        np.testing.assert_allclose(f.acquisition["camera"].timestamps[:], expected, atol=1e-9)
    assert (ttl["first_edge"], ttl["pre_roll_edges"], ttl["post_roll_edges"], ttl["missing_frames"],
            ttl["stale_frames"]) == (pre + 1, pre, post, 0, 0)


def test_drift_advisory_is_written_into_the_file(session, tmp_path):
    copy = _copy(session, tmp_path)
    csv_path = copy / _producer(copy, "treadmill")["output_path"]
    table = pd.read_csv(csv_path)
    table["device_us"] = table["device_us"] * 1.001  # a 1000 ppm fast oscillator
    table.to_csv(csv_path, index=False)

    out = nwb.build(copy)
    with NWBHDF5IO(str(out), "r") as io:
        f = io.read()
        assert "treadmill_clock_delta: clock drift" in f.scratch["advisories"].data
        assert "ppm" in f.processing["timing"]["treadmill_clock_delta"].comments


def test_a_stalled_counter_read_does_not_move_frames(session, built, tmp_path):
    copy = _copy(session, tmp_path)
    csv_path = copy / _producer(copy, "ttl")["output_path"]
    table = pd.read_csv(csv_path)
    stalled = len(table) // 2
    table.loc[stalled, "t_read_post"] = table.loc[stalled, "t_read_pre"] + 0.6
    table.to_csv(csv_path, index=False)

    out = nwb.build(copy)
    with NWBHDF5IO(str(built), "r") as io:
        expected = io.read().acquisition["camera"].timestamps[:]
    with NWBHDF5IO(str(out), "r") as io:
        moved = io.read().acquisition["camera"].timestamps[:] - expected
    assert np.abs(moved).max() < 0.02  # about a poll interval, not the stalled read's 0.3 s midpoint


def test_micromanager_receipts_follow_a_bending_wall_clock():
    core = 1_700_000_000.0 + np.arange(0, 3600, 0.05)  # an hour at 20 fps, on the wall clock
    elapsed = core - core[0]
    wall_minus_host = 0.004 + 1.2e-5 * elapsed + 0.3 * (elapsed / 3600) ** 2
    at = pd.Series(core).groupby(np.arange(len(core)) // nwb.CORE_CLOCK_BLOCK_FRAMES).median().to_numpy()
    session = SimpleNamespace(core_clock=lambda camera: (at, -np.interp(at, core, wall_minus_host)))
    camera = SimpleNamespace(time_basis=SimpleNamespace(clock_source="micromanager_core", known_offset_s=0.0))
    stamps = pd.to_datetime(core, unit="s").strftime("%Y-%m-%d %H:%M:%S.%f")

    receipt = nwb._receipt_unix(session, camera, [{"TimeReceivedByCore": s} for s in stamps])
    np.testing.assert_allclose(receipt, core - wall_minus_host, atol=1e-4)


def test_failed_write_leaves_no_file(session, tmp_path, monkeypatch):
    copy = _copy(session, tmp_path)

    def fail(self, container, *args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(nwb.NWBHDF5IO, "write", fail)
    with pytest.raises(RuntimeError):
        nwb.build(copy)
    assert not list(copy.glob("*.nwb")) and not list(copy.glob("*_aligned_timestamps.csv"))
    assert not list(copy.glob(".*.tmp"))


_STALLED_BUILDER = """
import sys, time
from mesofield.data import nwb

def stall(self, container, *args, **kwargs):
    print("writing", flush=True)
    time.sleep(60)

nwb.NWBHDF5IO.write = stall
nwb.build(sys.argv[1])
"""


def test_hard_kill_mid_write_leaves_only_the_temp_sibling(session, tmp_path):
    copy = _copy(session, tmp_path)
    child = subprocess.Popen(
        [sys.executable, "-c", _STALLED_BUILDER, str(copy)],
        cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True,
    )
    try:
        for line in child.stdout:
            if line.strip() == "writing":
                break
    finally:
        child.kill()
        child.wait()
    assert not list(copy.glob("*.nwb"))
    assert len(list(copy.glob(".*.nwb.*.tmp"))) == 1


def test_builder_imports_no_acquisition_modules():
    code = (
        "import sys, mesofield.data.nwb\n"
        "bad = [m for m in sys.modules if m.startswith(('mesofield.devices', "
        "'mesofield.hardware', 'mesofield.engines', 'mesofield.gui'))]\n"
        "print(bad)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"
