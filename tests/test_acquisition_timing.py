"""Acquisition-side timing contract: start order, NI polling, shared paths, manifest."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import mesofield.devices.mocks  # noqa: F401
from mesofield.base import Procedure
from mesofield.data import contract
from mesofield.devices.daq import Nidaq
from mesofield.hardware import HardwareManager


def test_start_all_orders_cameras_then_serial_then_trigger():
    started = []

    class _Dev:
        def __init__(self, name, order):
            self.name, self.start_order = name, order

        def start(self):
            started.append(self.name)

    hw = HardwareManager()
    hw.devices = {"nidaq": _Dev("nidaq", 100), "encoder": _Dev("encoder", 10), "cam": _Dev("cam", 0)}
    hw.start_all()
    assert started == ["cam", "encoder", "nidaq"]


def test_nidaq_counts_from_arm_and_stamps_trigger_at_start():
    daq = Nidaq({"development_mode": True, "poll_interval": 0.005})
    daq.arm(None)
    time.sleep(0.05)
    assert daq.get_data(), "counter must be polled before any device starts"
    daq.start()
    time.sleep(0.05)
    daq.stop()

    rows = [payload for _ts, payload in daq.get_data()]
    assert [r["poll_seq"] for r in rows] == list(range(len(rows)))
    assert all(r["t_read_pre"] <= r["t_read_post"] for r in rows)
    meta = daq.timing_metadata()
    assert meta["timestamp_kind"] == "exposure"
    assert rows[0]["t_read_pre"] < meta["trigger_command_unix_s"] < rows[-1]["t_read_post"]


def test_camera_writes_to_the_path_datamanager_assigned(tmp_path):
    from mesofield.devices.mocks import MockFrameProducer

    cam = MockFrameProducer({"id": "cam"})
    cam.file_type = "mp4"
    assigned = tmp_path / "func" / "stamp_sub-1_ses-01_task-t_meso.mp4"
    cam.output_path = str(assigned)
    cam.set_writer(lambda *a: pytest.fail("make_path must not mint a second path"))
    assert cam.writer._filename == str(assigned)
    assert cam.metadata_path == str(assigned) + "_frame_metadata.json"


def _run(proc, seconds=0.3):
    proc.run()
    time.sleep(seconds)
    proc.cleanup()
    manifest_path = next(Path(proc.data_dir).rglob("manifest.json"))
    return manifest_path.parent, json.loads(manifest_path.read_text())


def test_manifest_names_real_files_sharing_one_stamp(hardware_yaml, experiment_json, tmp_path):
    proc = Procedure(
        hardware=str(hardware_yaml(camera=True)),
        config=str(experiment_json()),
        experiment_directory=str(tmp_path / "out"),
    )
    root, manifest = _run(proc)

    timing = manifest["extra"][contract.EXTRA_KEY]
    assert timing["raw_format"] == contract.RAW_FORMAT
    assert {"unix_s", "uncertainty_s", "utc_offset_s"} <= set(timing["clock_anchor"])
    assert timing["streams"]["wheel"] == {"timestamp_kind": "receipt", "clock": "wall_unix_s"}
    for producer in manifest["producers"]:
        assert (root / producer["output_path"]).is_file(), producer["output_path"]
    for rel in timing["session_files"].values():
        assert (root / rel).is_file(), rel

    names = [Path(p["output_path"]).name for p in manifest["producers"]]
    names += [Path(rel).name for rel in timing["session_files"].values()]
    assert len({n[:15] for n in names}) == 1, names
    assert proc.paths.queue.endswith("_dataqueue.csv")
    assert not list(root.glob(".*.tmp"))


def test_output_outside_session_root_is_recorded_not_fatal(hardware_yaml, experiment_json, tmp_path):
    proc = Procedure(
        hardware=str(hardware_yaml()),
        config=str(experiment_json()),
        experiment_directory=str(tmp_path / "out"),
    )
    proc.run()
    elsewhere = tmp_path / "elsewhere" / "wheel.csv"
    proc.hardware.devices["wheel"].output_path = str(elsewhere)
    time.sleep(0.2)
    proc.cleanup()

    manifest = json.loads(next((tmp_path / "out").rglob("manifest.json")).read_text())
    (wheel,) = [p for p in manifest["producers"] if p["device_id"] == "wheel"]
    assert Path(wheel["output_path"]) == elsewhere.resolve()
    assert elsewhere.is_file()
