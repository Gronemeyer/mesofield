from __future__ import annotations
"""
DataManager & DataSaver Workflow Overview
1. Initialization
    ├─ dm = DataManager()
    └─ dm.setup(config, path, devices)
2. Saving experiment outputs via DataSaver
    ├─ dm.saver.configuration()       # writes experiment config to disk
    ├─ dm.saver.all_hardware()        # writes hardware outputs
    ├─ dm.saver.all_notes()           # writes notes.txt if any
    └─ dm.saver.writer_for(camera)    # returns writer & updates camera output paths
"""

from dataclasses import dataclass, field
from typing import IO, Optional, List, Any, Dict, Iterable
from logging import Logger

import os
import queue
import csv
import json
import threading
import time
import pandas as pd

from mesofield import clock
from mesofield.config import ExperimentConfig
from mesofield.data.writer import OMEWriter, CV2Writer
from mesofield.utils._logger import get_logger, log_this_fr, hyperlink


@dataclass
class DataPacket:
    """Entry in :class:`DataQueue`."""

    device_id: str
    push_unix_s: float
    payload: Any
    device_ts: float | None = None
    meta: Dict[str, Any] = field(default_factory=dict)


class DataQueue:
    """Thread-safe queue for data streaming between devices and consumers.

    Registered DataProducer (the :class:`DataManager`) devices can push data packets to this queue,
    which can then be consumed by other parts of the system.
    """

    def __init__(self, maxsize: int = 0) -> None:
        self._queue: queue.Queue[DataPacket] = queue.Queue(maxsize)

    def push(
        self,
        device_id: str,
        payload: Any,
        *,
        device_ts: float | None = None,
        **meta: Any,
    ) -> None:
        """Add a new data packet to the queue, stamped with :func:`clock.unix_now`."""
        self._queue.put(DataPacket(device_id, clock.unix_now(), payload, device_ts, meta))

    def pop(self, block: bool = True, timeout: float | None = None) -> DataPacket:
        """Return the next :class:`DataPacket` from the queue."""
        return self._queue.get(block=block, timeout=timeout)

    def empty(self) -> bool:
        return self._queue.empty()

    def clear(self) -> None:
        """Discard any packets still queued."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break


@dataclass
class DataPaths:
    """Structured storage for all output paths used by the :class:`DataSaver`.

    Relies on the :class:`ExperimentConfig` to generate paths based on the
    experiment's BIDS directory using the `make_path` method, which relies
    on HardwareDevices implementing a file_type, bids_type.

    These paths can then be passed to HardwareDevice.save_data(path)
    """
    configuration: str
    notes: str
    timestamps: str
    hardware: Dict[str, str] = field(default_factory=dict)
    writers: Dict[str, str] = field(default_factory=dict)
    queue: str = ""

    @classmethod
    def build(cls, cfg: ExperimentConfig) -> DataPaths:
        cfg_paths = {
            "configuration": cfg.make_path("configuration", "csv"),
            "notes": cfg.make_path("notes", "txt"),
            "timestamps": cfg.make_path("timestamps", "csv"),
        }
        hw_paths: Dict[str, str] = {}
        for dev_id, device in cfg.hardware.devices.items():
            args = getattr(device, "path_args", {})
            suffix = args.get("suffix", dev_id)
            ext = args.get("extension", getattr(device, "file_type", "dat"))
            bids_type = args.get("bids_type", getattr(device, "bids_type"))
            hw_paths[dev_id] = cfg.make_path(suffix, ext, bids_type)
        return cls(
            configuration=cfg_paths["configuration"],
            notes=cfg_paths["notes"],
            timestamps=cfg_paths["timestamps"],
            hardware=hw_paths,
            writers={},
            queue=cfg.make_path("dataqueue", "csv", "beh"),
        )

@dataclass
class DataSaver:
    """Helper class for saving experiment data to disk.

    This class handles saving configuration, hardware data, notes, timestamps,
    and camera data to disk.

    Takes paths generated from :class:`DataPaths` instance and calls `Device.save_data(path)`
    on all hardware devices that implement this method.

    (NOTE: If a device does not implement `save_data`, it will be skipped.)

    Takes an :class:`ExperimentConfig` to save configuration.
    """

    cfg: ExperimentConfig
    paths: DataPaths = field(init=False)
    logger: Logger = field(default_factory=lambda: get_logger("DataSaver"))

    def __post_init__(self) -> None:
        self.paths = DataPaths.build(self.cfg)
        self.logger.debug(f"Prepared output paths: {self.paths}")

    def configuration(self) -> None:
        path = self.paths.configuration
        try:
            params = self.cfg.items()
            df = pd.DataFrame(params.items(), columns=["Parameter", "Value"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            df.to_csv(path, index=False)
            self.logger.info(
                f"Configuration {hyperlink(path, os.path.basename(path))} [saved]"
            )
        except Exception as e:
            self.logger.error(f"Error saving configuration: {e}")

    def all_hardware(self) -> None:
        for dev_id, path in self.paths.hardware.items():
            device = self.cfg.hardware.devices.get(dev_id)
            if not device:
                continue
            try:
                path = getattr(device, "output_path", None) or path
                os.makedirs(os.path.dirname(path), exist_ok=True)
                device.output_path = path
                if hasattr(device, "save_data"):
                    device.save_data(path)
                self.logger.info(
                    f"Device {dev_id} data {hyperlink(path, os.path.basename(path))} [saved]"
                )
            except Exception as e:
                self.logger.error(f"Error saving device {dev_id}: {e}")

    def all_notes(self) -> None:
        if not self.cfg.notes:
            return
        path = self.paths.notes
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write("\n".join(self.cfg.notes))
            self.logger.info(f"Notes {hyperlink(path, os.path.basename(path))} [saved]")
        except Exception as e:
            self.logger.error(f"Error saving notes: {e}")

    def save_timestamps(self, id, start_time, stop_time) -> None:
        path = self.paths.timestamps
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", newline="") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["device_id", "started", "stopped"])
                writer.writerow([id, start_time, stop_time])
                for dev_id, device in self.cfg.hardware.devices.items():
                    started = getattr(device, "_started", "")
                    stopped = getattr(device, "_stopped", "")
                    writer.writerow([dev_id, started, stopped])
            self.logger.info(
                f"Timestamps {hyperlink(path, os.path.basename(path))} [saved]"
            )
        except Exception as e:
            self.logger.error(f"Error saving timestamps: {e}")


# push_unix_s: when the device emitted (receipt); pop_unix_s: when the logger
# wrote the row (dequeue). Both on clock.unix_now().
QUEUE_COLUMNS = (
    "push_unix_s", "pop_unix_s", "queue_latency_s", "device_ts", "device_id", "payload",
)


class DataManager:
    """Wrapper providing :class:`DataSaver` and :class:`DataQueue`.

    The queue logger streams ``dataqueue.csv`` as packets arrive and flushes
    every :attr:`flush_rows` rows or :attr:`flush_interval_s` seconds, whichever
    comes first. A hard kill (``taskkill /F``, a driver crash) loses at most
    that tail.
    """

    flush_rows: int = 100
    flush_interval_s: float = 0.5
    queue_join_timeout_s: float = 5.0

    def __init__(self) -> None:
        self.save: DataSaver
        self.queue = DataQueue()
        self.logger = get_logger("DataManager")

        self.devices: List[Any] = []
        self._registered_ids: set[str] = set()

        self.queue_log_path: Optional[str] = None
        self._queue_file: Optional[IO[str]] = None
        self._payload_keys: list[str] = []

        self._queue_thread: Optional[threading.Thread] = None
        self._stop_queue: bool = False

    def setup(
        self, config: ExperimentConfig, devices: Iterable[Any] | None = None
    ) -> None:
        """Attach configuration and optionally register devices."""
        self.save = DataSaver(config)
        # Assign each device its allocated output path up front (it was just
        # built once by DataPaths). Devices that write their own file during the
        # run -- e.g. subprocess stimuli like MousePortal -- can then read
        # ``self.output_path`` at arm time and write to the
        # ExperimentConfig-authoritative path instead of inventing one. Devices
        # saved by DataSaver get the same path reassigned at save (idempotent).
        for dev_id, path in self.save.paths.hardware.items():
            device = config.hardware.devices.get(dev_id)
            if device is not None:
                device.output_path = path
        if devices is not None:
            self.register_devices(devices)

    #@log_this_fr
    def register_devices(self, devices: Iterable[Any]) -> None:
        """Register a list of hardware devices with the manager.

        Any device exposing a :class:`mesofield.signals.DeviceSignals`
        bundle on ``device.signals`` is registered.  Devices that do not
        emit on ``signals.data`` (e.g. stimulus devices) are still tracked
        but contribute nothing to the queue.
        """
        for dev in devices:
            if hasattr(dev, "signals"):
                self.register_hardware_device(dev)

    # ------------------------------------------------------------------
    def start_queue_logger(self, path: str | None = None) -> None:
        """Begin streaming :class:`DataQueue` packets to ``dataqueue.csv``.

        Dict payloads whose device declares them in ``dataqueue_payload_schema``
        get one column per field; every other payload is written whole to the
        ``payload`` column (dicts as JSON).
        """
        if path is None and getattr(self, "save", None):
            path = self.save.paths.queue
        if path is None:
            return

        self.queue_log_path = path
        self._stop_queue = False
        # Drop any packets left over from a prior run in this session.
        self.queue.clear()

        keys: dict[str, None] = {}
        for dev in self.devices:
            schema = getattr(dev, "dataqueue_payload_schema", None) or {}
            if schema.get("payload_format") == "dict":
                keys.update(dict.fromkeys(schema["payload_fields"]))
        self._payload_keys = list(keys)

        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._queue_file = open(path, "w", newline="")
        self._queue_writer = csv.writer(self._queue_file)
        self._queue_writer.writerow([*QUEUE_COLUMNS, *self._payload_keys])
        self._queue_file.flush()
        self.logger.info(
            f"Streaming {hyperlink(path, os.path.basename(path))}; a hard kill loses "
            f"at most the last {self.flush_rows} rows / {self.flush_interval_s:g} s"
        )

        self._queue_thread = threading.Thread(
            target=self._queue_writer_loop,
            daemon=True,
        )
        self._queue_thread.start()

    def stop_queue_logger(self) -> None:
        """Stop the queue logging thread and close ``dataqueue.csv``."""
        self._stop_queue = True
        if self._queue_thread:
            self._queue_thread.join(timeout=self.queue_join_timeout_s)
            if self._queue_thread.is_alive():
                self.logger.error(
                    f"Queue logger did not stop within {self.queue_join_timeout_s:g} s; "
                    "closing dataqueue.csv with the rows already flushed."
                )
            self._queue_thread = None
        if self._queue_file is not None:
            self._queue_file.close()
            self._queue_file = None

    def _queue_writer_loop(self) -> None:
        pending = 0
        last_flush = time.monotonic()
        while not self._stop_queue or not self.queue.empty():
            try:
                pkt = self.queue.pop(timeout=0.1)
            except queue.Empty:
                pkt = None
            if pkt is not None:
                self._queue_writer.writerow(self._queue_row(pkt))
                pending += 1
            if pending and (
                pending >= self.flush_rows
                or time.monotonic() - last_flush >= self.flush_interval_s
            ):
                self._queue_file.flush()
                pending = 0
                last_flush = time.monotonic()
        self._queue_file.flush()

    def _queue_row(self, pkt: DataPacket) -> list[Any]:
        pop = clock.unix_now()
        base = [pkt.push_unix_s, pop, pop - pkt.push_unix_s, pkt.device_ts, pkt.device_id]
        payload = pkt.payload
        blanks = [""] * len(self._payload_keys)
        if isinstance(payload, dict):
            if payload.keys() <= set(self._payload_keys):
                return [*base, "", *(payload.get(k, "") for k in self._payload_keys)]
            payload = json.dumps(payload, default=str)
        return [*base, payload, *blanks]

    def register_hardware_device(self, device: Any) -> None:
        """Track a hardware device and connect its data stream to the queue.

        Devices expose a uniform :class:`mesofield.signals.DeviceSignals`
        bundle on ``device.signals``.  We simply connect ``signals.data``
        to push ``(payload, device_ts)`` packets onto the queue.  Devices
        that never emit on ``signals.data`` (e.g. ``StimulusDevice``) are
        registered but never produce queue entries.
        """
        dev_id = getattr(device, "device_id", getattr(device, "id", "unknown"))
        if device in self.devices or dev_id in self._registered_ids:
            return

        self.devices.append(device)
        self._registered_ids.add(dev_id)

        signals = getattr(device, "signals", None)
        data_sig = getattr(signals, "data", None) if signals is not None else None
        if data_sig is None or not hasattr(data_sig, "connect"):
            return

        # Per-device queue filter/transform hook (see
        # ``BaseDataProducer.queue_payload``). Lets a device control what it
        # contributes to the dataqueue *independently* of the full-fidelity
        # ``signals.data`` stream (which still feeds the device's own CSV and
        # the live plots). Returning ``None`` drops the sample from the queue;
        # returning a (possibly reshaped) payload pushes that instead.
        # ``getattr`` keeps this safe for Qt/camera devices that duck-type the
        # signal contract without inheriting ``BaseDataProducer``.
        queue_filter = getattr(device, "queue_payload", None)

        def _push(payload: Any, device_ts: Any = None, *, _id=dev_id) -> None:
            if queue_filter is not None:
                try:
                    payload = queue_filter(payload)
                except Exception:
                    return
                if payload is None:
                    return
            self.queue.push(_id, payload, device_ts=device_ts)

        try:
            data_sig.connect(_push)
        except Exception:
            pass

    #TODO: move this logic to DataSaver
    def get_device_outputs(self, subject: str, session: str) -> pd.DataFrame:
        """Return a DataFrame of output file paths for registered devices."""
        records = {}
        for dev in self.devices:
            dev_id = getattr(dev, "device_id", getattr(dev, "id", "unknown"))
            out = getattr(dev, "output_path", None)
            if out:
                key = (dev.device_type, dev_id, "file")
                records[key] = out

                # derive metadata path if attribute not set
                meta = getattr(dev, "metadata_path", None)
                if not meta:
                    if out.endswith("ome.tiff"):
                        meta = out.replace("ome.tiff", "ome.tiff_frame_metadata.json")
                    elif out.endswith("ome.tif"):
                        meta = out.replace("ome.tif", "ome.tif_frame_metadata.json")
                if meta and os.path.exists(meta):
                    key = (dev.device_type, dev_id, "metadata")
                    records[key] = meta
        if not records:
            return pd.DataFrame()
        idx = pd.MultiIndex.from_arrays([[subject], [session]], names=["Subject", "Session"])
        return pd.DataFrame(records, index=idx)
