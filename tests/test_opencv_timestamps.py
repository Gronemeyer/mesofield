"""OpenCVCamera frame timestamps, driven by a fake capture instead of a camera."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from mesofield import clock  # noqa: E402
from mesofield.data import nwb  # noqa: E402
from mesofield.devices.cameras import OpenCVCamera  # noqa: E402
from mesofield.playback import _load_frame_timestamps  # noqa: E402

GRAB_S, DECODE_S = 0.01, 0.03


class _FakeCapture:
    """grab() waits GRAB_S for a frame to arrive; retrieve() spends DECODE_S decoding."""

    def __init__(self, camera: OpenCVCamera, n_frames: int) -> None:
        self.camera, self.n_frames = camera, n_frames
        self.arrived: list[float] = []
        self.decoded: list[float] = []

    def isOpened(self):
        return True

    def grab(self):
        if len(self.arrived) == self.n_frames:
            self.camera._stop = True
            return False
        time.sleep(GRAB_S)
        self.arrived.append(clock.unix_now())
        return True

    def retrieve(self):
        time.sleep(DECODE_S)
        self.decoded.append(clock.unix_now())
        return True, np.zeros((4, 6, 3), dtype=np.uint8)

    def get(self, prop):
        return 33.3 * len(self.arrived)

    def release(self):
        pass


def test_frames_are_stamped_when_they_arrive_not_after_decode(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(OpenCVCamera, "initialize", lambda self: True)
    cam = OpenCVCamera({"id": "cam", "backend": "opencv", "fps": 1000})
    capture = _FakeCapture(cam, n_frames=5)
    monkeypatch.setattr(cam, "_open_capture", lambda: capture)
    cam.writer = None

    cam.run()

    stamps = [ts for _idx, ts, _ms in cam._frame_timestamps]
    assert len(stamps) == 5
    for arrived, stamp, decoded in zip(capture.arrived, stamps, capture.decoded):
        assert arrived <= stamp < decoded - DECODE_S / 2

    sidecar = tmp_path / "cam.mp4_frame_metadata.json"
    sidecar.write_text(json.dumps({"frame_metadatas": {}, **cam._frame_metadata()}))
    assert _load_frame_timestamps(sidecar) == stamps
    assert [f["backend_ms"] for f in cam._frame_metadata()["frames"]] == pytest.approx(
        [33.3 * n for n in range(1, 6)]
    )


def test_builder_reads_capture_loop_stamps():
    records = [{"index": 0, "device_ts": 100.5}, {"index": 1, "device_ts": 100.6}]
    current = SimpleNamespace(time_basis=SimpleNamespace(clock_source="wall_unix_s", known_offset_s=0.0))
    np.testing.assert_allclose(nwb._receipt_unix(SimpleNamespace(timing={}), current, records), [100.5, 100.6])

    # Sessions recorded before the anchored clock stamped perf_counter().
    legacy = SimpleNamespace(time_basis=SimpleNamespace(clock_source="monotonic_s", known_offset_s=0.0))
    session = SimpleNamespace(timing={"clock_anchor": {"unix_s": 1000.0, "perf_counter_s": 100.0}})
    np.testing.assert_allclose(nwb._receipt_unix(session, legacy, records), [1000.5, 1000.6])
