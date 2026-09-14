"""Long acquisitions start at once and keep per-frame state out of the garbage collector's way."""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import useq
from pymmcore_plus import CMMCorePlus
from pymmcore_plus.core._sequencing import SequencedEvent

from mesofield.data.writer import CV2Writer, OMEWriter
from mesofield.engines import DevEngine


def test_a_two_hour_sequence_starts_as_one_burst_without_an_event_per_frame():
    engine = DevEngine(CMMCorePlus())
    sequence = useq.MDASequence(time_plan={"interval": 0, "loops": 360_000})

    started = time.perf_counter()
    (burst,) = engine.event_iterator(sequence)
    assert time.perf_counter() - started < 1  # validating every frame's event took ~15 s
    assert isinstance(burst, SequencedEvent) and len(burst.events) == 360_000
    assert burst.events[123_456].index["t"] == 123_456


def test_writers_keep_frame_metadata_as_text_and_write_the_same_sidecar(tmp_path):
    sequence = useq.MDASequence(time_plan={"interval": 0, "loops": 3})
    metas = [{"camera_metadata": {"ImageNumber": str(i)}, "property_values": []} for i in range(3)]
    writer = OMEWriter(tmp_path / "meso.ome.tiff")
    writer.sequenceStarted(sequence)
    for event, meta in zip(sequence, metas):
        writer.frameReady(np.zeros((4, 4), dtype=np.uint16), event, meta)
    assert not any(gc.is_tracked(frame) for frame in writer.frame_metadatas["p0"])
    writer.sequenceFinished(sequence)
    assert json.loads((tmp_path / "meso.ome.tiff_frame_metadata.json").read_text()) == {"p0": metas}

    video = CV2Writer(tmp_path / "cam.mp4", fps=30.5)
    video.finish(extra_metadata={"frames": [{"index": 0, "device_ts": 1.5}]})
    assert json.loads((tmp_path / "cam.mp4_frame_metadata.json").read_text()) == {
        "frame_metadatas": {}, "frames": [{"index": 0, "device_ts": 1.5}],
    }
