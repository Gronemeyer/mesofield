"""Acquisition conventions preserved from the retired ingest layer."""

import numpy as np
import pandas as pd
import pytest

from mesofield.data import conventions as C


def test_frame_times_from_per_edge_rows():
    counts = np.arange(1, 21)
    times = 0.01 * counts
    frames = C.frame_times_from_edges(counts, times, n_frames=10, pulses_per_frame=2)
    np.testing.assert_allclose(frames, 0.01 * (1 + 2 * np.arange(10)))


def test_frame_times_from_per_poll_samples_interpolate_between_polls():
    # Polls saw 0, 3, 5, 9 edges; edges truly arrive every 10 ms.
    counts = np.array([0, 3, 5, 9])
    times = np.array([0.0, 0.03, 0.05, 0.09])
    frames = C.frame_times_from_edges(counts, times, n_frames=5, pulses_per_frame=2)
    np.testing.assert_allclose(frames, [0.01, 0.03, 0.05, 0.07, 0.09])


def test_frame_times_extrapolate_past_last_sample():
    counts = np.array([1, 2, 3, 4])
    times = np.array([0.01, 0.02, 0.03, 0.04])
    frames = C.frame_times_from_edges(counts, times, n_frames=3, pulses_per_frame=2)
    np.testing.assert_allclose(frames, [0.01, 0.03, 0.05])


def test_edge_times_from_polls_centre_edges_in_their_share_of_the_poll_interval():
    counts = np.array([0, 0, 2, 2, 3])
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(C.edge_times_from_polls(counts, times, [1, 2, 3]), [1.25, 1.75, 3.5])
    # Past the last reading, edges continue at the mean edge period (2 s here).
    np.testing.assert_allclose(C.edge_times_from_polls(counts, times, [4]), [5.5])


def test_edges_recorded_as_zero_width_polls_keep_their_times():
    edge_times = 0.01 * np.arange(1, 11) + 0.003
    counts = np.column_stack([np.arange(0, 10), np.arange(1, 11)]).ravel()
    times = np.repeat(edge_times, 2)
    np.testing.assert_allclose(C.edge_times_from_polls(counts, times, np.arange(1, 11)), edge_times)


def test_partition_parameters():
    subject, session, other = C.partition_parameters(
        {"subject": "JG01", "session": "14", "sex": "M", "DOB": "4/22/26",
         "PT": "33", "genotype": "", "task": "etohlate"}
    )
    assert subject == {"sex": "M", "DOB": "4/22/26"}
    assert session == {"PT": "33"}
    assert other == {"task": "etohlate"}


def test_psychopy_t0_adds_first_keypress_rt():
    frame = pd.DataFrame({
        "expStart": ["2024-01-10 14h32.05.000000 -0500", None],
        "key_resp_2.rt": [None, 1.25],
    })
    t0 = C.psychopy_t0(frame)
    assert pd.Timestamp(t0) == pd.Timestamp("2024-01-10 14:32:06.25-05:00")


def test_psychopy_t0_requires_keypress():
    with pytest.raises(ValueError):
        C.psychopy_t0(pd.DataFrame({"expStart": ["2024-01-10 14h32.05.000000 -0500"]}))
