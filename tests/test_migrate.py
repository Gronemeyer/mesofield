"""Legacy sessions migrate to the current contract and build on the same timeline.

The golden session is rewritten in the raw shapes the pre-contract backlog has: no
``extra["mesofield"]``, a manifest that names the YAML suffix instead of the file
the camera wrote, naive local ``packet_ts`` and ``TimeReceivedByCore`` (the latter
on a Micro-Manager clock that runs off the host clock), a boot-origin
``queue_elapsed``, and one NI row per edge.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from pynwb import NWBHDF5IO

from mesofield.data import nwb
from mesofield.migrate.cli import main
from mesofield.migrate.legacy import migrate

GOLDEN = Path(__file__).parent / "fixtures" / "timing_golden"
TZ = "America/New_York"
# Micro-Manager's receipt clock: 5 ms ahead of the host clock and gaining 100 ppm.
CORE_OFFSET_S, CORE_DRIFT = 0.005, 1e-4


def _local(unix) -> pd.Series:
    stamps = pd.to_datetime(pd.Series(unix), unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    return stamps.dt.strftime("%Y-%m-%d %H:%M:%S.%f")


def _core_clock(unix) -> np.ndarray:
    unix = np.asarray(unix, dtype=np.float64)
    return unix + CORE_OFFSET_S + CORE_DRIFT * (unix - unix[0])


def _legacy_session(tmp_path: Path) -> tuple[Path, dict]:
    root = Path(shutil.copytree(GOLDEN, tmp_path / "golden"))
    session = next((root / "data").rglob("manifest.json")).parent
    manifest = json.loads((session / "manifest.json").read_text())
    timing = manifest["extra"].pop("mesofield")
    producers = {p["device_id"]: p for p in manifest["producers"]}
    for producer in producers.values():
        producer["time_basis"] = {"clock_source": "wall_unix_s", "units": "seconds",
                                  "epoch_unix_s": None, "known_offset_s": 0.0, "description": None}

    camera = producers["camera"]
    records = json.loads((session / camera["metadata_path"]).read_text())["p0"]
    receipt = pd.to_datetime([r["TimeReceivedByCore"] for r in records], utc=True)
    reference = {"receipt_unix": receipt.as_unit("ns").asi8 / 1e9, "n_frames": len(records)}
    written = camera["output_path"].replace("_meso.", "_mesoscope.")
    (session / camera["output_path"]).rename(session / written)
    (session / camera["metadata_path"]).unlink()
    camera["metadata_path"] = written + "_frame_metadata.json"
    local = _local(_core_clock(reference["receipt_unix"]))
    (session / camera["metadata_path"]).write_text(json.dumps({"p0": [
        {"camera_metadata": {"TimeReceivedByCore": s, "ImageNumber": str(i), "Width": "16", "Height": "12"}}
        for i, s in enumerate(local)
    ]}))

    queue_path = session / timing["session_files"]["dataqueue"]
    queue = pd.read_csv(queue_path)
    frames = queue["device_id"] == "camera"
    queue["device_ts"] = queue["device_ts"].astype(object)
    queue.loc[frames, "device_ts"] = _local(_core_clock(queue.loc[frames, "device_ts"].astype(float))).to_numpy()
    reference["perf_epoch"] = timing["clock_anchor"]["unix_s"] - 250_000.0
    legacy_queue = pd.DataFrame({
        "queue_elapsed": queue["pop_unix_s"] - reference["perf_epoch"],
        "packet_ts": _local(queue["push_unix_s"]),
    })
    pd.concat([legacy_queue, queue.drop(columns=["push_unix_s", "pop_unix_s", "queue_latency_s"])], axis=1).to_csv(
        queue_path, index=False
    )

    ttl_path = session / producers["ttl"]["output_path"]
    polls = pd.read_csv(ttl_path)
    rows, seen = [], 0
    for t, count in zip(polls["t_read_pre"], polls["count"]):
        rows += [(t, k) for k in range(seen + 1, count + 1)]
        seen = max(seen, count)
    pd.DataFrame(rows, columns=["timestamp", "payload"]).to_csv(ttl_path, index=False)
    producers["treadmill"]["data_type"] = "samples"

    (session / "manifest.json").write_text(json.dumps(manifest))
    return session, reference


def test_migrated_legacy_session_builds_on_the_same_timeline(tmp_path):
    session, reference = _legacy_session(tmp_path)
    assert any("legacy" in message for message in nwb.check(session).fatal)

    migrated = migrate(session / "manifest.json", TZ)
    assert migrated.name == "manifest.migrated.json"
    assert nwb.check(migrated).fatal == []
    out = nwb.build(migrated)

    with NWBHDF5IO(str(out), "r") as io:
        f = io.read()
        provenance = json.loads(f.scratch["provenance"].data)
        frames = f.acquisition["camera"]
        external_file = frames.external_file[0]
        timestamps = frames.timestamps[:]
        receipt = timestamps + f.processing["timing"]["camera_receipt_latency"].data[:] + provenance["session_t0_unix_s"]
        treadmill = f.acquisition["treadmill_speed"].timestamps[:]
        core = f.processing["timing"]["camera_core_clock_delta"]
        core_ppm = np.polyfit(core.timestamps[:], core.data[:], 1)[0] * 1e6
    assert provenance["builder"] == "migrated"
    assert provenance["session_t0_tier"] == "first_frame_edge"
    assert abs(provenance["clock_anchor"]["unix_s"] - reference["perf_epoch"]) < 0.01
    assert len(timestamps) == reference["n_frames"]
    assert external_file.endswith("_mesoscope.ome.tiff")
    # Receipts come back onto the host clock, to within a frame callback's latency.
    np.testing.assert_allclose(receipt, reference["receipt_unix"], atol=1e-3)
    assert abs(core_ppm - CORE_DRIFT * 1e6) < 20
    assert treadmill[0] < timestamps[-1] and treadmill[-1] > timestamps[0]


def test_a_current_manifest_is_not_migrated(tmp_path):
    session = next((Path(shutil.copytree(GOLDEN, tmp_path / "golden")) / "data").rglob("manifest.json"))
    with pytest.raises(ValueError, match="already follows"):
        migrate(session, TZ)


def test_cli_skips_an_unreadable_manifest(tmp_path):
    empty = tmp_path / "manifest.json"
    empty.write_text("")
    result = CliRunner().invoke(main, [str(empty), "--assume-tz", TZ])
    assert result.exit_code == 1
    assert "skip" in result.output
