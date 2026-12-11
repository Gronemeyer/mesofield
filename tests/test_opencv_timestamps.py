"""OpenCVCamera frame timestamps and encoding, driven by a fake capture instead of a camera."""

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

PERIOD_S, COPY_S = 0.05, 0.005


class _FakeCapture:
    """DirectShow-shaped capture: grab() returns at once and retrieve() waits for the next frame.

    Frame k arrives at ``start + k * PERIOD_S``. Only the latest frame is kept, so a
    loop that falls behind skips frames.
    """

    def __init__(self, camera: OpenCVCamera, n_frames: int) -> None:
        self.camera, self.n_frames = camera, n_frames
        self.start = clock.unix_now()
        self.served = -1
        self.arrived: list[float] = []

    def isOpened(self):
        return True

    def grab(self):
        return True

    def retrieve(self):
        if len(self.arrived) == self.n_frames:
            self.camera._stop = True
            return False, None
        k = max(int((clock.unix_now() - self.start) / PERIOD_S), self.served + 1)
        arrival = self.start + k * PERIOD_S
        time.sleep(max(0.0, arrival - clock.unix_now()) + COPY_S)
        self.served = k
        self.arrived.append(arrival)
        return True, np.zeros((4, 6, 3), dtype=np.uint8)

    def get(self, prop):
        return -1.0

    def release(self):
        pass


class _StallingWriter:
    """Encoder that stalls for several frame periods on its first frame."""

    def __init__(self) -> None:
        self.written = 0
        self.metadata: dict | None = None

    def begin(self, width, height, is_color):
        pass

    def add_frame(self, frame):
        if self.written == 0:
            time.sleep(5 * PERIOD_S)
        self.written += 1

    def finish(self, extra_metadata=None):
        self.metadata = extra_metadata


def _camera(monkeypatch, n_frames: int, writer=None) -> tuple[OpenCVCamera, _FakeCapture]:
    monkeypatch.setattr(OpenCVCamera, "initialize", lambda self: True)
    cam = OpenCVCamera({"id": "cam", "backend": "opencv", "fps": 1 / PERIOD_S})
    capture = _FakeCapture(cam, n_frames)
    monkeypatch.setattr(cam, "_open_capture", lambda: capture)
    cam.writer = writer
    cam._frame_width, cam._frame_height = 6, 4
    return cam, capture


def _stamps(cam: OpenCVCamera) -> list[float]:
    return [ts for _idx, ts, _ms in cam._frame_timestamps]


def test_frames_are_stamped_when_retrieve_returns_them(qapp, monkeypatch, tmp_path):
    cam, capture = _camera(monkeypatch, n_frames=5)
    cam.run()

    stamps = _stamps(cam)
    assert len(stamps) == 5
    for arrived, stamp in zip(capture.arrived, stamps):
        assert arrived <= stamp < arrived + PERIOD_S / 2

    sidecar = tmp_path / "cam.mp4_frame_metadata.json"
    sidecar.write_text(json.dumps({"frame_metadatas": {}, **cam._frame_metadata()}))
    assert _load_frame_timestamps(sidecar) == stamps


def test_a_stalled_encoder_neither_delays_capture_nor_drops_frames(qapp, monkeypatch):
    writer = _StallingWriter()
    cam, capture = _camera(monkeypatch, n_frames=10, writer=writer)
    cam.run()

    assert np.allclose(np.diff(capture.arrived), PERIOD_S)
    assert writer.written == len(_stamps(cam)) == len(writer.metadata["frames"]) == 10
    assert cam.write_backlog_max >= 3


def test_a_recording_stops_once_the_session_duration_has_elapsed(qapp, monkeypatch):
    cam, _capture = _camera(monkeypatch, n_frames=1000, writer=_StallingWriter())
    cam._duration_s = 10 * PERIOD_S
    cam.run()

    stamps = _stamps(cam)
    assert 8 <= len(stamps) <= 11
    assert stamps[-1] - stamps[0] < cam._duration_s


def test_builder_reads_capture_loop_stamps():
    records = [{"index": 0, "device_ts": 100.5}, {"index": 1, "device_ts": 100.6}]
    current = SimpleNamespace(time_basis=SimpleNamespace(clock_source="wall_unix_s", known_offset_s=0.0))
    np.testing.assert_allclose(nwb._receipt_unix(SimpleNamespace(timing={}), current, records), [100.5, 100.6])

    # Sessions recorded before the anchored clock stamped perf_counter().
    legacy = SimpleNamespace(time_basis=SimpleNamespace(clock_source="monotonic_s", known_offset_s=0.0))
    session = SimpleNamespace(timing={"clock_anchor": {"unix_s": 1000.0, "perf_counter_s": 100.0}})
    np.testing.assert_allclose(nwb._receipt_unix(session, legacy, records), [1000.5, 1000.6])
