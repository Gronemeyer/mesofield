"""PsychoPy in the NWB: its declared CSV becomes stimulus_presentations on the session timeline."""

from __future__ import annotations

import base64
import json
import shutil
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO

from mesofield.data import contract, nwb

FIXTURES = Path(__file__).parent / "fixtures"
KEY_RT = 5.716063

# Rows shaped like a vis_stim gratings CSV: setup routines, the trigger routine
# with its keypress, then trials whose grating component has no .stopped column.
ROWS = [
    {"Custom_Imports.started": 0.002, "Custom_Imports.stopped": 0.0024},
    {"Custom_Trigger.started": 0.0025, "key_resp_2.started": 0.0087,
     "Custom_Trigger.stopped": 5.7368, "key_resp_2.keys": "space", "key_resp_2.rt": KEY_RT},
    {"trials.thisN": 0, "display_gratings.started": 5.7374, "stim_grayScreen.started": 5.7530,
     "stim_grating.started": 8.7550, "display_gratings.stopped": 10.7399},
    {"trials.thisN": 1, "display_gratings.started": 10.7402, "stim_grayScreen.started": 10.7566,
     "stim_grating.started": 13.7427, "display_gratings.stopped": 15.7439},
]


def _session_with_psychopy(tmp_path: Path) -> tuple[Path, float]:
    root = Path(shutil.copytree(FIXTURES / "timing_golden", tmp_path / "golden"))
    session = next((root / "data").rglob("manifest.json")).parent
    manifest = json.loads((session / "manifest.json").read_text())

    exp_start = manifest["extra"][contract.EXTRA_KEY]["clock_anchor"]["unix_s"] - 2.0
    stamp = datetime.fromtimestamp(exp_start, tz=timezone.utc).astimezone()
    table = pd.DataFrame(ROWS)
    table["expStart"] = stamp.strftime("%Y-%m-%d %Hh%M.%S.%f %z")
    table.to_csv(session / "beh" / "psychopy.csv", index=False)

    manifest["producers"].append({
        "device_id": "psychopy", "device_type": "stimulus", "data_type": "psychopy",
        "bids_type": "beh", "file_type": "csv", "output_path": "beh/psychopy.csv",
        "metadata_path": None, "sampling_rate_hz": None,
        "time_basis": {"clock_source": "monotonic_s", "units": "seconds", "epoch_unix_s": None,
                       "known_offset_s": 0.0, "description": None},
        "calibration": {}, "sidecars": [], "dataqueue_schema": None,
    })
    manifest["extra"][contract.EXTRA_KEY]["streams"]["psychopy"] = {
        "timestamp_kind": "exposure", "clock": "psychopy_expStart",
    }
    (session / "manifest.json").write_text(json.dumps(manifest))
    return session, exp_start


def test_components_after_the_keypress_become_stimulus_presentations(tmp_path):
    session, exp_start = _session_with_psychopy(tmp_path)
    assert nwb.check(session).fatal == []
    out = nwb.build(session)

    with NWBHDF5IO(str(out), "r") as io:
        f = io.read()
        t0 = json.loads(f.scratch["provenance"].data)["session_t0_unix_s"]
        table = f.intervals["stimulus_presentations"].to_dataframe()

    # Setup and trigger routines began before the keypress and are left out.
    assert set(table["component"]) == {"display_gratings", "stim_grayScreen", "stim_grating"}
    assert len(table) == 6
    assert list(table["start_time"]) == sorted(table["start_time"])

    first = table[(table["component"] == "stim_grayScreen") & (table["trials_thisN"] == "0.0")].iloc[0]
    np.testing.assert_allclose(first["start_time"], exp_start + 5.7530 - t0, atol=1e-5)
    # No .stopped: the gray screen ends when the grating starts.
    np.testing.assert_allclose(first["stop_time"], exp_start + 8.7550 - t0, atol=1e-5)
    grating = table[(table["component"] == "stim_grating") & (table["trials_thisN"] == "0.0")].iloc[0]
    np.testing.assert_allclose(grating["stop_time"], exp_start + 10.7399 - t0, atol=1e-5)


def test_psychopy_device_saves_to_its_assigned_path(tmp_path):
    from mesofield.devices.psychopy_device import PsychoPyDevice

    script = tmp_path / "stim.py"
    script.write_text("print('PSYCHOPY_READY', flush=True)\n")
    config = types.SimpleNamespace(
        psychopy_path=str(script),
        psychopy_parameters={"subject": "S1", "save_path": "ignored"},
    )
    dev = PsychoPyDevice({})
    assigned = tmp_path / "beh" / "stamp_sub-S1_ses-01_task-grat_psychopy.csv"
    dev.output_path = str(assigned)
    dev.prepare(config)

    params = json.loads(base64.b64decode(dev._params_b64))
    assert params["save_path"] == str(assigned).removesuffix(".csv")
    assert dev.output_path == str(assigned)
    assert dev.timing_metadata()["clock"] == "psychopy_expStart"
