"""MousePortal in the NWB: declared files, treadmill-joined clock, trials, ITIs, corridor.

``fixtures/mouseportal_sim`` is real-format MousePortal output from its headless
simulator. Each test places it into a copy of the golden session, re-timed so
MousePortal's clock runs ``SKEW`` seconds ahead of the host and every frame logs
the treadmill sample it last received.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO

from mesofield.data import contract, nwb

FIXTURES = Path(__file__).parent / "fixtures"
SKEW = 0.25


def _session_with_mouseportal(tmp_path: Path, joinable: bool = True) -> tuple[Path, pd.DataFrame]:
    root = Path(shutil.copytree(FIXTURES / "timing_golden", tmp_path / "golden"))
    session = next((root / "data").rglob("manifest.json")).parent
    manifest = json.loads((session / "manifest.json").read_text())
    treadmill_entry = next(p for p in manifest["producers"] if p["device_id"] == "treadmill")
    treadmill = pd.read_csv(session / treadmill_entry["output_path"])

    stem = "beh/sim_portal"
    samples = pd.read_csv(FIXTURES / "mouseportal_sim" / "sim_portal-samples.csv")
    shift = treadmill["timestamp"].iloc[0] + 0.5 + SKEW - samples["timestamp"].iloc[0]
    for name in ("samples", "events", "trials"):
        table = samples if name == "samples" else pd.read_csv(FIXTURES / "mouseportal_sim" / f"sim_portal-{name}.csv")
        for column in ("timestamp", "flip_timestamp", "start_timestamp", "end_timestamp"):
            if column in table:
                table[column] += shift
        if name == "samples":
            host = table["timestamp"] - SKEW
            k = np.searchsorted(treadmill["timestamp"].to_numpy(), host.to_numpy(), side="right") - 1
            table["treadmill_device_us"] = treadmill["device_us"].to_numpy()[k] if joinable else np.nan
            table["treadmill_age"] = host - treadmill["timestamp"].to_numpy()[k] if joinable else np.nan
        table.to_csv(session / f"{stem}-{name}.csv", index=False, na_rep="n/a")
    shutil.copy(FIXTURES / "mouseportal_sim" / "sim_portal-timing.json", session / f"{stem}-timing.json")

    manifest["producers"].append({
        "device_id": "mouseportal", "device_type": "stimulus", "data_type": "corridor",
        "bids_type": "beh", "file_type": "csv",
        "output_path": f"{stem}-samples.csv", "metadata_path": f"{stem}-timing.json",
        "sampling_rate_hz": None,
        "time_basis": {"clock_source": "wall_unix_s", "units": "seconds", "epoch_unix_s": 0.0,
                       "known_offset_s": 0.0, "description": None},
        "calibration": {}, "dataqueue_schema": None,
        "sidecars": [
            {"path": f"{stem}-events.csv", "role": "events", "schema_version": None, "description": None},
            {"path": f"{stem}-trials.csv", "role": "trials", "schema_version": None, "description": None},
        ],
    })
    manifest["extra"][contract.EXTRA_KEY]["streams"]["mouseportal"] = {
        "timestamp_kind": "exposure", "clock": "wall_unix_s",
        "join": {"column": "treadmill_device_us", "stream": "treadmill"},
    }
    (session / "manifest.json").write_text(json.dumps(manifest))
    trials = pd.read_csv(session / f"{stem}-trials.csv")
    return session, trials


def _read(out: Path):
    io = NWBHDF5IO(str(out), "r")
    return io, io.read()


def test_mouseportal_lands_on_the_host_timeline_through_the_treadmill(tmp_path):
    session, trials = _session_with_mouseportal(tmp_path)
    assert nwb.check(session).fatal == []
    out = nwb.build(session)

    io, f = _read(out)
    try:
        t0 = json.loads(f.scratch["provenance"].data)["session_t0_unix_s"]
        delta = f.processing["timing"]["mouseportal_clock_delta"].data[:]
        np.testing.assert_allclose(delta, SKEW, atol=1e-6)

        table = f.trials.to_dataframe()
        assert len(table) == len(trials)
        np.testing.assert_allclose(table["start_time"], trials["start_timestamp"] - SKEW - t0, atol=1e-6)
        assert list(table["condition"]) == list(trials["condition"])

        assert len(f.intervals["inter_trial_intervals"]) == 2
        position = f.processing["behavior"]["Position"]["corridor_position"]
        assert len(position.data) == 362
        aligned = pd.read_csv(nwb.aligned_timestamps_path(out))
        np.testing.assert_allclose(
            aligned.loc[aligned["stream"] == "corridor", "time_s"], position.timestamps[:], atol=1e-6,
        )
        # Velocity series link the position timestamps instead of copying them.
        assert f.processing["behavior"]["corridor_velocity"].timestamps.name == position.timestamps.name
        assert "TRIAL_START" in list(f.acquisition["mouseportal_events"].data[:])
        advisories = f.scratch["advisories"].data if "advisories" in f.scratch else ""
        assert "mouseportal" not in advisories
    finally:
        io.close()

    from nwbinspector import Importance, inspect_nwbfile

    blocking = {Importance.ERROR, Importance.CRITICAL, Importance.PYNWB_VALIDATION}
    assert [m for m in inspect_nwbfile(nwbfile_path=out) if m.importance in blocking] == []


def test_mouseportal_without_treadmill_samples_uses_its_own_anchor(tmp_path):
    session, trials = _session_with_mouseportal(tmp_path, joinable=False)
    out = nwb.build(session)

    io, f = _read(out)
    try:
        assert "mouseportal: no treadmill samples to join on" in f.scratch["advisories"].data
        t0 = json.loads(f.scratch["provenance"].data)["session_t0_unix_s"]
        np.testing.assert_allclose(f.trials.to_dataframe()["start_time"], trials["start_timestamp"] - t0, atol=1e-6)
    finally:
        io.close()


def test_mouseportal_device_declares_the_files_it_writes(tmp_path):
    from mesofield.devices.mouseportal_device import MousePortalDevice

    config = SimpleNamespace(subject="S1", session="01", task="corridor", hardware=None, get=lambda key: {})
    dev = MousePortalDevice({})
    dev._config = config
    dev.output_path = str(tmp_path / "beh" / "stamp_sub-S1_ses-01_task-corridor_mouseportal.csv")
    dev.prepare(config)

    stem = str(tmp_path / "beh" / "stamp_sub-S1_ses-01_task-corridor_mouseportal")
    assert dev.output_path == f"{stem}-samples.csv"
    assert dev.metadata_path == f"{stem}-timing.json"
    assert {s["role"]: s["path"] for s in dev.sidecars()} == {
        "events": f"{stem}-events.csv", "trials": f"{stem}-trials.csv",
    }
    portal_cfg = json.loads((tmp_path / "beh" / "mouseportal_cfg.json").read_text())
    assert portal_cfg["logging"]["output_path"] == stem
