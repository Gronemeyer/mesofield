"""Tier A timing regression: the committed golden session, replayed and rebuilt.

``fixtures/timing_golden`` is a recorded session (see ``fixtures/make_timing_golden.py``).
Every commit rebuilds its NWB and holds the result to the ``golden`` section of
``mesofield/data/timing_bounds.yaml``, and replays it through the playback devices
to confirm they report the same timestamps the builder wrote.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO

from mesofield.data import nwb, timing_check

GOLDEN = Path(__file__).parent / "fixtures" / "timing_golden"


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    root = Path(shutil.copytree(GOLDEN, tmp_path_factory.mktemp("golden") / GOLDEN.name))
    return next((root / "data").rglob("manifest.json")).parent


@pytest.fixture(scope="module")
def built(session):
    return nwb.build(session)


def test_golden_session_meets_timing_bounds(built):
    results = timing_check.evaluate(built, "golden")
    assert results, "no metrics matched the golden bounds"
    assert [r for r in results if not r.ok] == []


def test_playback_replays_the_timestamps_the_builder_wrote(session, built):
    from mesofield.playback import discover_playback_context

    ctx = discover_playback_context(session, speed=1000.0)
    emitted: dict[str, list[float]] = {}
    for dev_id, device in ctx.procedure.hardware.devices.items():
        device.signals.data.connect(lambda _p, ts, _id=dev_id: emitted.setdefault(_id, []).append(ts))
    assert ctx.procedure.run_until_finished(timeout=30)

    with NWBHDF5IO(str(built), "r") as io:
        f = io.read()
        t0 = json.loads(f.scratch["provenance"].data)["session_t0_unix_s"]
        exposure = f.acquisition["camera"].timestamps[:]
        latency = f.processing["timing"]["camera_receipt_latency"].data[:]
        treadmill = f.acquisition["treadmill_speed"].timestamps[:]
    np.testing.assert_allclose(emitted["camera"], exposure + latency + t0, atol=1e-5)
    np.testing.assert_allclose(emitted["treadmill"], treadmill + t0, atol=1e-5)
