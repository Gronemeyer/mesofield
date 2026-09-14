"""Rewrite a legacy session's manifest at the current acquisition contract.

Legacy sessions (no ``extra["mesofield"]``) stamped host time four ways:
``time.time()`` in producer CSVs, naive local wall time in Micro-Manager's
``TimeReceivedByCore`` and the dataqueue's ``packet_ts``, and a boot-origin
``perf_counter()`` in the dataqueue's ``queue_elapsed`` and OpenCV frame stamps.
The perf_counter epoch is measurable because ``packet_ts`` and ``queue_elapsed``
share every dataqueue row.

:func:`migrate` writes ``<manifest>.migrated.json`` beside the legacy manifest,
plus ``*.migrated.csv`` copies of raw files whose shape changed. Raw files are
never modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from mesokit_schema import AcquisitionManifest, TimeBasis

from mesofield.data import contract
from mesofield.utils.atomic import atomic_path, atomic_write_text

SIDECAR_TAIL = "_frame_metadata.json"


def _unix(local: pd.Series, tz: str) -> pd.Series:
    """Naive local timestamps, read in ``tz``, as Unix seconds."""
    aware = pd.to_datetime(local).dt.tz_localize(tz)
    return (aware - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    with atomic_path(path) as tmp:
        table.to_csv(tmp, index=False)


def _migrated_name(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.name.removesuffix(path.suffix)}.migrated{suffix}")


def _dataqueue(path: Path, tz: str) -> tuple[Path, dict]:
    """Normalise the dataqueue's time columns; return its copy and the clock anchor."""
    queue = pd.read_csv(path, low_memory=False)
    push = _unix(queue["packet_ts"], tz)
    epoch = push - queue["queue_elapsed"]
    perf_epoch = float(epoch.mean())
    table = pd.DataFrame({"push_unix_s": push, "pop_unix_s": perf_epoch + queue["queue_elapsed"]})
    table["queue_latency_s"] = table["pop_unix_s"] - table["push_unix_s"]
    table = pd.concat([table, queue.drop(columns=["queue_elapsed", "packet_ts"])], axis=1)
    out = _migrated_name(path, ".csv")
    _write_csv(table, out)
    anchor = {
        "unix_s": perf_epoch,
        "perf_counter_s": 0.0,
        "uncertainty_s": float(epoch.std()),
        "source": "legacy dataqueue: mean(packet_ts - queue_elapsed)",
    }
    return out, anchor


def _nidaq(path: Path) -> Path:
    """Legacy NI rows are one per edge; rewrite them as the poll rows ``Nidaq`` records.

    Each edge time becomes a zero-width poll interval (the previous count, then the
    new one, at the same time), so the edges keep their recorded times.
    """
    edges = pd.read_csv(path)
    polls = edges.groupby("timestamp", sort=False)["payload"].max()
    t = np.repeat(polls.index.to_numpy(), 2)
    after = polls.to_numpy()
    count = np.column_stack([np.concatenate([[0], after[:-1]]), after]).ravel()
    out = _migrated_name(path, ".csv")
    _write_csv(pd.DataFrame({
        "timestamp": t, "poll_seq": np.arange(len(t)), "t_read_pre": t, "t_read_post": t, "count": count,
    }), out)
    return out


def migrate(manifest_path: str | Path, assume_tz: str) -> Path:
    """Write ``<manifest>.migrated.json`` for a legacy manifest and return its path.

    ``assume_tz`` is the IANA zone the acquisition computer's clock was set to
    (e.g. ``America/New_York``); every naive local timestamp is read in it.
    """
    manifest_path = Path(manifest_path)
    root = manifest_path.parent
    legacy = AcquisitionManifest.read(manifest_path)
    if contract.EXTRA_KEY in legacy.extra:
        raise ValueError(f"{manifest_path.name} already follows the current contract")

    task = f"_task-{legacy.session.task}_"
    first = Path(legacy.producers[0].output_path).name
    prefix = first[: first.index(task) + len(task)]
    queue, anchor = _dataqueue(next(root.rglob(f"{prefix}dataqueue.csv")), assume_tz)
    utc_offset_s = pd.Timestamp(legacy.started_at).tz_convert(assume_tz).utcoffset().total_seconds()
    anchor["utc_offset_s"] = utc_offset_s

    producers, streams, cameras = [], {}, []
    for entry in legacy.producers:
        update: dict = {}
        if entry.device_type == "camera":
            cameras.append(entry)
            if not (root / entry.output_path).exists():
                update["output_path"] = entry.metadata_path.removesuffix(SIDECAR_TAIL)
            sidecar = json.loads((root / entry.metadata_path).read_text(encoding="utf-8"))
            if "frames" in sidecar:  # OpenCV capture loop: perf_counter stamps
                update["time_basis"] = TimeBasis(clock_source="monotonic_s", epoch_unix_s=anchor["unix_s"])
            else:  # Micro-Manager: naive local TimeReceivedByCore
                update["time_basis"] = TimeBasis(clock_source="micromanager_core", known_offset_s=-utc_offset_s)
        elif entry.device_type == "encoder":
            columns = pd.read_csv(root / entry.output_path, nrows=0).columns
            update["data_type"] = "treadmill" if "device_us" in columns else "samples"
            update["time_basis"] = TimeBasis(clock_source="wall_unix_s", epoch_unix_s=0.0)
        elif entry.device_type == "nidaq":
            update["output_path"] = _nidaq(root / entry.output_path).relative_to(root).as_posix()
            update["data_type"] = "ttl_edges"
            update["time_basis"] = TimeBasis(clock_source="wall_unix_s", epoch_unix_s=0.0)
        else:
            raise ValueError(f"no migration for {entry.device_type} producer {entry.device_id!r}")
        migrated = entry.model_copy(update=update)
        producers.append(migrated)
        streams[entry.device_id] = {
            "timestamp_kind": "exposure" if entry.device_type == "nidaq" else "receipt",
            "clock": migrated.time_basis.clock_source,
        }
        if migrated.data_type == "treadmill":
            streams[entry.device_id]["device_clock"] = {"column": "device_us", "units": "us", "timestamp_kind": "exposure"}

    session_files = {"dataqueue": queue.relative_to(root).as_posix()}
    for name, ext in (("configuration", "csv"), ("timestamps", "csv"), ("notes", "txt")):
        if (root / f"{prefix}{name}.{ext}").exists():
            session_files[name] = f"{prefix}{name}.{ext}"
    # Legacy manifests do not record the primary device; the OME-TIFF camera was.
    primary = next((c for c in cameras if c.file_type == "ome.tiff"), cameras[0] if cameras else None)

    extra = {
        **legacy.extra,
        contract.EXTRA_KEY: {
            "raw_format": contract.RAW_FORMAT,
            "builder": "migrated",
            "migrated_from": manifest_path.name,
            "assumed_tz": assume_tz,
            "clock_anchor": anchor,
            "primary_device": primary.device_id if primary else None,
            "streams": streams,
            "session_files": session_files,
        },
    }
    out = _migrated_name(manifest_path, ".json")
    atomic_write_text(out, legacy.model_copy(update={"producers": producers, "extra": extra}).to_json())
    return out
