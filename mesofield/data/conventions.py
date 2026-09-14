"""Acquisition conventions shared by the NWB builder and post-hoc appenders.

These encode facts about the rig and the stimulus/analysis tools that are not
recoverable from the raw files themselves.
"""

from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd

#: Edges the NI counter receives per mesoscope frame (Dhyana "Global Exposure" output).
PULSES_PER_FRAME = 1

#: suite2p dF/F: ``F - NEUROPIL_SCALE * Fneu``, baseline at this percentile.
NEUROPIL_SCALE = 0.3
BASELINE_PERCENTILE = 3.0

#: experiment.json subject parameters that describe the animal vs. the session.
SUBJECT_KEYS = ("sex", "genotype", "DOS", "DOB")
SESSION_KEYS = ("weight", "XYZ", "PT")

#: PsychoPy logs no absolute stimulus time; time zero is ``expStart + key_resp*.rt``.
KEYPRESS_RT_COLUMN = re.compile(r"key_resp.*\.rt$")


def partition_parameters(params: dict) -> tuple[dict, dict, dict]:
    """Split flat experiment parameters into ``(subject, session, other)``."""
    present = {k: v for k, v in params.items() if v not in (None, "")}
    subject = {k: present[k] for k in SUBJECT_KEYS if k in present}
    session = {k: present[k] for k in SESSION_KEYS if k in present}
    other = {
        k: v for k, v in present.items()
        if k not in subject and k not in session and k not in ("subject", "session")
    }
    return subject, session, other


def interpolate_edge_times(
    counts: np.ndarray, times: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Time of each cumulative edge number in ``edges``.

    ``counts``/``times`` sample a monotonic edge counter. Edge times are linearly
    interpolated between samples and extrapolated past either end with the slope
    of the outermost pair.
    """
    counts = np.asarray(counts, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    out = np.interp(edges, counts, times)
    lo, hi = edges < counts[0], edges > counts[-1]
    out[lo] = times[0] + (edges[lo] - counts[0]) * (times[1] - times[0]) / (counts[1] - counts[0])
    out[hi] = times[-1] + (edges[hi] - counts[-1]) * (times[-1] - times[-2]) / (counts[-1] - counts[-2])
    return out


def frame_times_from_edges(
    counts: np.ndarray,
    times: np.ndarray,
    n_frames: int,
    pulses_per_frame: int = PULSES_PER_FRAME,
) -> np.ndarray:
    """Onset time of each frame: frame ``k`` begins at edge ``1 + k * pulses_per_frame``."""
    edges = 1 + pulses_per_frame * np.arange(n_frames)
    return interpolate_edge_times(counts, times, edges)


def edge_period(counts: np.ndarray, times: np.ndarray) -> float:
    """Mean seconds per edge between the first and last change of a polled counter."""
    counts = np.asarray(counts, dtype=np.float64)
    changed = np.flatnonzero(np.diff(counts)) + 1
    return float((times[changed[-1]] - times[changed[0]]) / (counts[changed[-1]] - counts[changed[0]]))


def edge_times_from_polls(
    counts: np.ndarray, times: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Time of each cumulative edge number, from a polled edge counter.

    ``counts`` is the (non-decreasing) cumulative count read at ``times``. The
    edges first seen at a poll arrived since the previous poll; each is placed at
    the centre of its equal share of that interval, which biases it toward
    neither poll. A row repeated at the same time with the previous count is a
    zero-width interval, so individually recorded edges keep their exact times.
    Edges past the last reading continue at the mean edge period.
    """
    counts = np.asarray(counts, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    j = np.clip(np.searchsorted(counts, edges, side="left"), 1, len(counts) - 1)
    c0, c1, t0, t1 = counts[j - 1], counts[j], times[j - 1], times[j]
    out = t0 + (edges - c0 - 0.5) / (c1 - c0) * (t1 - t0)
    past = edges > counts[-1]
    if past.any():
        last = edge_times_from_polls(counts, times, [counts[-1]])[0]
        out[past] = last + (edges[past] - counts[-1]) * edge_period(counts, times)
    return out


def parse_psychopy_exp_start(value: str) -> datetime:
    """Parse PsychoPy's ``expStart`` (``2024-01-10 14h32.05.123456 -0500``)."""
    text = str(value).strip().replace("h", ":", 1)
    text = re.sub(r":(\d{2})\.(\d{2}\.\d+)", r":\1:\2", text)
    return pd.to_datetime(text).to_pydatetime()


def psychopy_keypress_rt(frame: pd.DataFrame) -> float:
    """Seconds from ``expStart`` to the start keypress (the first ``key_resp*.rt``)."""
    for col in frame.columns:
        if KEYPRESS_RT_COLUMN.match(str(col)):
            rt = pd.to_numeric(frame[col], errors="coerce").dropna()
            if len(rt):
                return float(rt.iloc[0])
    raise ValueError("PsychoPy CSV has no key_resp*.rt value")


def psychopy_t0(frame: pd.DataFrame) -> datetime:
    """Stimulus time zero of a PsychoPy CSV: ``expStart`` plus the first keypress RT."""
    exp_start = parse_psychopy_exp_start(frame["expStart"].dropna().iloc[0])
    return exp_start + pd.Timedelta(seconds=psychopy_keypress_rt(frame))
