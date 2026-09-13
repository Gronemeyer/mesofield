"""NI-DAQ: camera start trigger out, frame-TTL edge counter in.

The counter input (``ctr``, terminal PFI0 by default) receives a camera's
exposure-out TTL: ``pulses_per_frame`` rising edges per frame, declared in that
camera's ``frame_ttl`` config. The counter is then the exposure clock for that
camera only. The DO line (``lines``) carries a start pulse for a camera in
external-trigger mode.

:meth:`arm` starts counting before any device starts, so no edge is missed
whether the camera waits for the trigger or free-runs. :meth:`start` pulses the
DO line; ``start_order`` 100 puts it after every camera. A background thread
polls the cumulative count and records one row per poll,
``{poll_seq, t_read_pre, t_read_post, count}``, on
:func:`mesofield.clock.unix_now`. Edges between two polls are not individually
timed.

``nidaqmx`` is imported lazily so this module loads on machines without the NI
driver; ``development_mode`` short-circuits every hardware call.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Optional

from mesofield import DeviceRegistry, clock
from mesofield.clock import TimestampKind
from mesofield.devices.base import BaseDataProducer

if TYPE_CHECKING:
    from mesofield.config import ExperimentConfig


@DeviceRegistry.register("nidaq")
class Nidaq(BaseDataProducer):
    """Camera start trigger + frame-TTL edge counter on an NI-DAQ board."""

    device_type: ClassVar[str] = "nidaq"
    file_type: ClassVar[str] = "csv"
    bids_type: ClassVar[Optional[str]] = "beh"
    data_type: ClassVar[str] = "ttl_edges"
    start_order: ClassVar[int] = 100
    timestamp_kind: ClassVar[TimestampKind] = TimestampKind.EXPOSURE

    dataqueue_payload_schema: ClassVar[Optional[dict]] = {
        "device_id": "nidaq",
        "payload_format": "dict",
        "payload_fields": {
            "poll_seq": "int",
            "t_read_pre": "float",
            "t_read_post": "float",
            "count": "int",
        },
        "description": "One row per counter poll; count is the cumulative rising-edge count since arm.",
    }

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        cfg = dict(cfg or {})
        cfg.setdefault("id", "nidaq")
        super().__init__(cfg, **kwargs)

        self.device_name: str = self.cfg.get("device_name", "Dev1")
        self.lines: str = self.cfg.get("lines", "port0/line0")
        self.ctr: str = self.cfg.get("ctr", "ctr0")
        self.io_type: str = self.cfg.get("io_type", "DO")
        self.pulse_width: float = float(self.cfg.get("pulse_width", 0.001))
        self.poll_interval: float = float(self.cfg.get("poll_interval", 0.01))
        self.development_mode: bool = bool(self.cfg.get("development_mode", False))

        self._ci: Any = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Cumulative edge count at the latest poll; drives the GUI indicator.
        self.pulse_count: int = 0
        self.trigger_unix_s: Optional[float] = None
        self._poll_seq = 0

    # -- hardware helpers ------------------------------------------------
    def _close_tasks(self) -> None:
        if self._ci is not None:
            try:
                self._ci.close()
            except Exception as exc:
                self.logger.debug(f"counter close failed: {exc}")
            self._ci = None

    def reset(self) -> None:
        """Stop polling (if running) and reset the NI-DAQ device."""
        self._halt()
        if self.development_mode:
            return
        import nidaqmx.system

        nidaqmx.system.Device(self.device_name).reset_device()

    def test_connection(self) -> None:
        """Pulse the DO line high ~3 s as a wiring check (logs, never raises)."""
        self.logger.info(f"Testing NI-DAQ {self.device_name}/{self.lines}")
        if self.development_mode:
            return
        import nidaqmx

        try:
            with nidaqmx.Task() as task:
                task.do_channels.add_do_chan(f"{self.device_name}/{self.lines}")
                task.write(True)
                time.sleep(3)
                task.write(False)
            self.logger.info("NI-DAQ connection OK")
        except nidaqmx.DaqError as exc:
            self.logger.error(f"NI-DAQ connection failed: {exc}")

    # -- lifecycle -------------------------------------------------------
    def arm(self, config: "ExperimentConfig") -> None:
        """Start counting and polling; the trigger waits for :meth:`start`."""
        self._halt()
        super().arm(config)
        self.pulse_count = 0
        self._poll_seq = 0
        self.trigger_unix_s = None
        if not self.development_mode:
            import nidaqmx
            from nidaqmx.constants import Edge

            # Do NOT reset the device here: reset_device() is async and fails the
            # counter's routing request that follows (-89130).
            self._ci = nidaqmx.Task(new_task_name=f"{self.device_id}_counter")
            self._ci.ci_channels.add_ci_count_edges_chan(
                f"{self.device_name}/{self.ctr}", edge=Edge.RISING, initial_count=0
            )
            self._ci.start()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker, name=f"Nidaq-{self.device_id}", daemon=True
        )
        self._thread.start()

    def start(self) -> bool:
        """Pulse the DO start trigger, stamping the command time."""
        if self.development_mode:
            self.trigger_unix_s = clock.unix_now()
        else:
            import nidaqmx

            with nidaqmx.Task(new_task_name=f"{self.device_id}_trigger") as do:
                do.do_channels.add_do_chan(f"{self.device_name}/{self.lines}")
                self.trigger_unix_s = clock.unix_now()
                do.write(True)
                time.sleep(self.pulse_width)
                do.write(False)
        return super().start()

    def _read_count(self) -> int:
        """Cumulative edge count since arm (unchanged in development mode)."""
        return int(self._ci.read()) if self._ci is not None else self.pulse_count

    def _poll(self) -> None:
        t_pre = clock.unix_now()
        self.pulse_count = self._read_count()
        t_post = clock.unix_now()
        self.record(
            {"poll_seq": self._poll_seq, "t_read_pre": t_pre, "t_read_post": t_post,
             "count": self.pulse_count},
            t_pre,
        )
        self._poll_seq += 1

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            self._poll()
            self._stop_event.wait(self.poll_interval)

    def _halt(self) -> None:
        """Stop polling, take one last reading, and release the counter."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._poll()
        self._thread = None
        self._close_tasks()

    def stop(self) -> bool:
        self._halt()
        return super().stop()

    def shutdown(self) -> None:
        self.stop()

    def timing_metadata(self) -> Dict[str, Any]:
        meta = super().timing_metadata()
        meta.update({
            "poll_interval_s": self.poll_interval,
            "trigger_command_unix_s": self.trigger_unix_s,
        })
        return meta
