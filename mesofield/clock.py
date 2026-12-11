"""Host clock shared by every producer in a session.

:func:`unix_now` pairs one ``time.time()`` reading with ``perf_counter`` and
counts forward on the monotonic clock, so host timestamps taken on any thread
advance together and never jump when the system clock is adjusted mid-session.
:func:`reanchor` is called at the start of every run.
"""

from __future__ import annotations

import time
from datetime import datetime
from enum import Enum


class TimestampKind(str, Enum):
    """The instant a timestamp marks. Orthogonal to which clock read it."""

    COMMAND = "command"    # software asked for the event
    EXPOSURE = "exposure"  # the physical event
    RECEIPT = "receipt"    # software learned of the event
    DEQUEUE = "dequeue"    # the data logger handled it
    DERIVED = "derived"    # computed from another stream


_anchor_unix_s = 0.0
_anchor_perf_s = 0.0
_anchor_uncertainty_s = 0.0


def reanchor() -> dict:
    """Pair ``time.time()`` with ``perf_counter`` at a system-clock tick edge.

    The observed tick is the anchor's uncertainty. Returns :func:`anchor`.
    """
    global _anchor_unix_s, _anchor_perf_s, _anchor_uncertainty_s
    start = time.time()
    while True:
        unix, perf = time.time(), time.perf_counter()
        if unix != start:
            break
    _anchor_unix_s, _anchor_perf_s, _anchor_uncertainty_s = unix, perf, unix - start
    return anchor()


def unix_now() -> float:
    """Unix seconds on the anchored monotonic timeline."""
    return _anchor_unix_s + (time.perf_counter() - _anchor_perf_s)


def anchor() -> dict:
    """The current anchor, as recorded in the acquisition manifest."""
    local = datetime.fromtimestamp(_anchor_unix_s).astimezone()
    return {
        "unix_s": _anchor_unix_s,
        "perf_counter_s": _anchor_perf_s,
        "uncertainty_s": _anchor_uncertainty_s,
        "utc_offset_s": local.utcoffset().total_seconds(),
    }


reanchor()
