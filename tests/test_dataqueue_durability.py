"""dataqueue.csv survives a hard kill up to the queue logger's last flush."""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

from mesofield.data.manager import DataManager

REPO_ROOT = Path(__file__).resolve().parents[1]

_PUSHER = """
import sys, time
from mesofield.data.manager import DataManager
from mesofield.signals import DeviceSignals

class Pusher:
    device_id = "pusher"
    def __init__(self):
        self.signals = DeviceSignals()

dm = DataManager()
dev = Pusher()
dm.register_hardware_device(dev)
dm.start_queue_logger(sys.argv[1])
print("ready", flush=True)
while True:
    dev.signals.data.emit(0, time.time())
    time.sleep(0.001)
"""


def test_dataqueue_survives_hard_kill(tmp_path):
    out = tmp_path / "dataqueue.csv"
    child = subprocess.Popen(
        [sys.executable, "-c", _PUSHER, str(out)],
        cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True,
    )
    try:
        for line in child.stdout:
            if line.strip() == "ready":
                break
        else:
            raise AssertionError("pusher exited before starting its queue logger")
        time.sleep(2.0)
    finally:
        killed_at = time.time()
        child.kill()  # TerminateProcess / SIGKILL: no finally blocks, no atexit
        child.wait()

    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > DataManager.flush_rows
    assert {r["device_id"] for r in rows} == {"pusher"}
    lost_s = killed_at - float(rows[-1]["device_ts"])
    assert lost_s < DataManager.flush_interval_s + 0.25, lost_s


def test_stop_queue_logger_returns_when_writer_is_wedged(tmp_path, monkeypatch):
    dm = DataManager()
    monkeypatch.setattr(dm, "_queue_writer_loop", lambda: time.sleep(5))
    monkeypatch.setattr(dm, "queue_join_timeout_s", 0.2)
    dm.start_queue_logger(str(tmp_path / "dataqueue.csv"))

    started = time.monotonic()
    dm.stop_queue_logger()
    assert time.monotonic() - started < 1.0
