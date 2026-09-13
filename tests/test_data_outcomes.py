"""Data-management units: DataPaths layout + DataSaver/DataManager outputs.

The integrated outcomes (per-device files, manifest, writer dispatch) are
covered by ``test_workflow`` and ``test_pipeline``. This module unit-tests the
pieces those don't isolate: the BIDS path layout ``DataPaths.build`` produces,
and the column layout of the streamed ``dataqueue.csv``.
"""

from __future__ import annotations

import csv
import json

import pytest

# Register mock device types for the hardware_yaml fixture.
import mesofield.devices.mocks  # noqa: F401
from mesofield.config import ExperimentConfig
from mesofield.data.manager import DataManager, DataPaths, DataSaver
from mesofield.signals import DeviceSignals


# --------------------------------------------------------------------------- #
# DataPaths.build -- BIDS layout per device
# --------------------------------------------------------------------------- #
def test_datapaths_build_bids_layout(experiment_config, tmp_path):
    cfg = experiment_config(camera=True)
    cfg.experiment_dir = str(tmp_path)
    cfg.hardware.initialize(cfg)  # materialize the mock devices

    paths = DataPaths.build(cfg)

    assert set(paths.hardware) == {"wheel", "camera"}
    wheel = paths.hardware["wheel"].replace("\\", "/")
    camera = paths.hardware["camera"].replace("\\", "/")
    assert "/beh/" in wheel and wheel.endswith("_wheel.csv")
    assert "/func/" in camera and camera.endswith("_meso.ome.tiff")

    assert paths.configuration.endswith("_configuration.csv")
    assert paths.timestamps.endswith("_timestamps.csv")
    assert paths.queue.replace("\\", "/").endswith("_dataqueue.csv")


# --------------------------------------------------------------------------- #
# DataManager queue logger -- streamed dataqueue.csv
# --------------------------------------------------------------------------- #
class _Producer:
    def __init__(self, device_id, schema=None):
        self.device_id = device_id
        self.dataqueue_payload_schema = schema
        self.signals = DeviceSignals()


def _read(path):
    with open(path, newline="") as fh:
        return list(csv.reader(fh))


def test_queue_logger_fans_declared_dict_payloads_to_columns(tmp_path):
    wheel = _Producer("wheel")
    treadmill = _Producer("treadmill", {
        "payload_format": "dict",
        "payload_fields": {"distance": "float", "speed": "float"},
    })
    camera = _Producer("camera")
    dm = DataManager()
    for dev in (wheel, treadmill, camera):
        dm.register_hardware_device(dev)

    out = tmp_path / "queue.csv"
    dm.start_queue_logger(str(out))
    wheel.signals.data.emit(5, None)
    treadmill.signals.data.emit({"distance": 1.5, "speed": 2.0}, 1234)
    camera.signals.data.emit({"frame_index": 0}, None)
    dm.stop_queue_logger()

    table = _read(out)
    assert table[0] == [
        "push_unix_s", "pop_unix_s", "queue_latency_s", "device_ts", "device_id",
        "payload", "distance", "speed",
    ]
    by_device = {r[4]: r for r in table[1:]}
    # Scalar payload sits in the payload column; dict columns blank.
    assert by_device["wheel"][5:] == ["5", "", ""]
    # Declared dict payload fans out; the payload column is blank.
    assert by_device["treadmill"][3] == "1234"
    assert by_device["treadmill"][5:] == ["", "1.5", "2.0"]
    # An undeclared dict payload stays whole in the payload column.
    assert json.loads(by_device["camera"][5]) == {"frame_index": 0}


def test_queue_logger_without_dict_schemas_has_single_payload_column(tmp_path):
    wheel = _Producer("wheel")
    dm = DataManager()
    dm.register_hardware_device(wheel)

    out = tmp_path / "queue.csv"
    dm.start_queue_logger(str(out))
    wheel.signals.data.emit(3, None)
    wheel.signals.data.emit(4, None)
    dm.stop_queue_logger()

    table = _read(out)
    assert table[0] == ["push_unix_s", "pop_unix_s", "queue_latency_s", "device_ts", "device_id", "payload"]
    assert [r[5] for r in table[1:]] == ["3", "4"]


# --------------------------------------------------------------------------- #
# DataSaver.configuration + save_timestamps
# --------------------------------------------------------------------------- #
@pytest.fixture
def saver(tmp_path):
    cfg = ExperimentConfig()
    cfg.experiment_dir = str(tmp_path)
    return DataSaver(cfg)


def test_configuration_writes_parameter_value_csv(saver):
    saver.cfg.set("subject", "M99")
    saver.configuration()

    table = _read(saver.paths.configuration)
    assert table[0] == ["Parameter", "Value"]
    rows = {r[0]: r[1] for r in table[1:]}
    assert rows.get("subject") == "M99"


def test_save_timestamps_writes_header_and_row(saver):
    saver.save_timestamps("PROTO", "2026-01-01T00:00:00", "2026-01-01T00:00:05")

    table = _read(saver.paths.timestamps)
    assert table[0] == ["device_id", "started", "stopped"]
    assert table[1][:3] == ["PROTO", "2026-01-01T00:00:00", "2026-01-01T00:00:05"]
