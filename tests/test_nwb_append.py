"""Post-hoc appenders: linked frame clock, provenance, refuse-or-force, and an intact original."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO

from mesofield.data import nwb
from mesofield.processing.nwb_append import DlcPupilAppender, MesomapAppender, Suite2pAppender

GOLDEN = Path(__file__).parent / "fixtures" / "timing_golden"
PLANE = {"indicator": "GCaMP8s", "location": "dorsal cortex", "excitation_lambda": 470.0, "emission_lambda": 525.0}


@pytest.fixture
def built(tmp_path):
    root = Path(shutil.copytree(GOLDEN, tmp_path / "golden"))
    out = nwb.build(next((root / "data").rglob("manifest.json")).parent)
    with NWBHDF5IO(str(out), "r") as io:
        n_frames = len(io.read().acquisition["camera"].timestamps)
    return out, n_frames


def _suite2p(tmp_path: Path, n: int) -> Path:
    plane = tmp_path / "plane0"
    plane.mkdir()
    rng = np.random.default_rng(0)
    np.save(plane / "F.npy", 100 + rng.random((3, n), dtype=np.float32))
    np.save(plane / "Fneu.npy", 20 + rng.random((3, n), dtype=np.float32))
    np.save(plane / "iscell.npy", np.array([[1, 0.9], [0, 0.2], [1, 0.8]]))
    stat = np.array(
        [{"xpix": np.array([1, 2, 3]), "ypix": np.array([4, 4, 5]), "lam": np.array([0.2, 0.5, 0.3])}] * 3,
        dtype=object,
    )
    np.save(plane / "stat.npy", stat, allow_pickle=True)
    return plane / "F.npy"


def _dlc(tmp_path: Path, n: int) -> Path:
    columns = pd.MultiIndex.from_product(
        [["DLC_resnet50"], [f"p{i}" for i in range(8)], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    values = np.random.default_rng(1).random((n, 24)) * 10
    values[:, 2::3] = 0.95
    values[0, 2::3] = 0.1  # no confident landmarks on the first frame
    path = tmp_path / "pupilDLC.csv"
    pd.DataFrame(values, columns=columns).to_csv(path)
    return path


def _mesomap(tmp_path: Path, n: int) -> Path:
    path = tmp_path / "meso.ome_traces.csv"
    pd.DataFrame({"frame": np.arange(n), "MOp": np.arange(n, dtype=float), "SSp": np.ones(n)}).to_csv(path, index=False)
    mask = np.zeros((12, 16), dtype=np.int32)
    mask[:6], mask[6:] = 1, 2
    np.save(path.with_suffix(".mask.npy"), mask)
    pd.DataFrame({"acronym": ["MOp", "SSp"], "mask_label": [1, 2]}).to_csv(path.with_suffix(".regions.csv"), index=False)
    return path


def test_appenders_link_the_frame_clock_and_record_provenance(built, tmp_path):
    out, n = built
    Suite2pAppender()([out, _suite2p(tmp_path, n)], image_series="camera", **PLANE)
    DlcPupilAppender()([out, _dlc(tmp_path, n)], image_series="camera")
    MesomapAppender()([out, _mesomap(tmp_path, n)], image_series="camera", **PLANE)

    with NWBHDF5IO(str(out), "r") as io:
        f = io.read()
        frames = f.acquisition["camera"].timestamps.name
        ophys = f.processing["ophys"]
        dff = ophys["DfOverF"]["dff"]
        assert dff.data.shape == (n, 3)
        assert dff.timestamps.name == frames
        assert len(ophys["suite2p_segmentation"]["suite2p_rois"]) == 3
        traces = ophys["mesomap_fluorescence"]["traces"]
        assert traces.timestamps.name == frames
        assert list(ophys["mesomap_segmentation"]["mesomap_regions"]["acronym"].data[:]) == ["MOp", "SSp"]
        diameter = f.processing["pupil"]["PupilTracking"]["pupil_diameter"]
        assert diameter.timestamps.name == frames
        assert np.isfinite(diameter.data[:]).all()
        assert len(f.processing["pupil"]["dlc_keypoints"]) == n
    for tool in ("suite2p", "dlc_pupil", "mesomap"):
        assert json.loads((out.parent / f"{tool}.process.json").read_text())["upstream_acquisition_hash"]

    from nwbinspector import Importance, inspect_nwbfile

    blocking = {Importance.ERROR, Importance.CRITICAL, Importance.PYNWB_VALIDATION}
    assert [m for m in inspect_nwbfile(nwbfile_path=out) if m.importance in blocking] == []


def test_second_append_is_refused_unless_forced(built, tmp_path):
    out, n = built
    plane = _suite2p(tmp_path, n)
    Suite2pAppender()([out, plane], image_series="camera", **PLANE)
    with pytest.raises(FileExistsError):
        Suite2pAppender()([out, plane], image_series="camera", **PLANE)

    Suite2pAppender()([out, plane], image_series="camera", force=True, **PLANE)
    with NWBHDF5IO(str(out), "r") as io:
        assert len(io.read().processing["ophys"]["suite2p_segmentation"]["suite2p_rois"]) == 3


def test_a_failed_append_leaves_the_original_byte_intact(built, tmp_path, monkeypatch):
    out, n = built
    before = hashlib.sha256(out.read_bytes()).hexdigest()

    def crash(self, nwbfile, sources, **params):
        raise RuntimeError("appender crashed")

    monkeypatch.setattr(Suite2pAppender, "append", crash)
    with pytest.raises(RuntimeError):
        Suite2pAppender()([out, _suite2p(tmp_path, n)], image_series="camera")
    assert hashlib.sha256(out.read_bytes()).hexdigest() == before
    assert not list(out.parent.glob(".*.tmp"))


def test_mesomap_rows_from_a_later_frame_take_their_own_frame_times(built, tmp_path):
    """mesomap drops skip_frames leading frames: its rows sit at the timestamps of the frames they name."""
    out, n = built
    traces = _mesomap(tmp_path, n)
    table = pd.read_csv(traces)
    table.iloc[1:].to_csv(traces, index=False)                 # frames 1 .. n-1, like skip_frames=1
    MesomapAppender()([out, traces], image_series="camera", **PLANE)
    with NWBHDF5IO(str(out), "r") as io:
        f = io.read()
        frames = f.acquisition["camera"].timestamps[:]
        series = f.processing["ophys"]["mesomap_fluorescence"]["traces"]
        np.testing.assert_array_equal(series.timestamps[:], frames[1:])
        assert series.data.shape == (n - 1, 2)


def test_mesomap_rows_outside_the_movie_are_refused(built, tmp_path):
    out, n = built
    traces = _mesomap(tmp_path, n)
    table = pd.read_csv(traces)
    table["frame"] += 5
    table.to_csv(traces, index=False)
    with pytest.raises(ValueError, match="names frames"):
        MesomapAppender()([out, traces], image_series="camera", **PLANE)
