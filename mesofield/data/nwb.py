"""Build an analysis-ready NWB file from a recorded session.

:func:`build` is a pure function of a session: it reads the ``manifest.json``
and the files that manifest names -- nothing is globbed and no device, hardware,
engine or GUI module is imported. :func:`check` runs first and separates fatal
problems (refuse to build) from advisories (build, and record them in the file).
Raw imaging is referenced in place via ``external_file``, never embedded, and
every frame's and sample's time on the session timeline is also written to a CSV
beside the file, for analysis straight from the raw files.

Every stream lands on one timeline whose zero is the session t0, resolved in
tiers: the exposure edge of a frame-TTL camera's first frame on an NI counter,
else the primary camera's first frame, else the procedure start time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd
from mesokit_schema import AcquisitionManifest, ProducerEntry
from hdmf.common import DynamicTable
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.behavior import Position, SpatialSeries
from pynwb.epoch import TimeIntervals
from pynwb.file import Subject
from pynwb.image import ImageSeries
from pynwb.misc import AnnotationSeries

from mesofield.clock import TimestampKind
from mesofield.data import contract
from mesofield.data.conventions import (
    edge_period, edge_times_from_polls, partition_parameters, psychopy_keypress_rt, psychopy_t0,
)
from mesofield.utils.atomic import atomic_path

try:
    from mesofield._version import __version__ as _MESOFIELD_VERSION
except Exception:  # pragma: no cover
    _MESOFIELD_VERSION = "0.0.0+unknown"

#: A frame-TTL counter may disagree with the frame count by this much before the
#: build is refused: max(frames, fraction of all frames). Smaller gaps are advisories.
EDGE_MISMATCH_FATAL_FRAMES = 5
EDGE_MISMATCH_FATAL_FRACTION = 0.001
#: A device-minus-host clock slope beyond this is recorded as an advisory.
DRIFT_ADVISORY_PPM = 100.0
#: Frame 0's edge is flagged as uncertain when the median receipt latency lies this
#: many edge periods from the exposure time.
FRAME_EDGE_UNCERTAIN_PERIODS = 0.25
#: Leading frames received this many frame periods later than the median latency
#: were exposed before their sequence restarted a free-running camera.
STALE_FRAME_PERIODS = 5
#: A counter read that took longer than this does not say when during it the count was taken.
POLL_READ_MAX_S = 0.005
#: Frames per block when reading Micro-Manager's clock offset. A block's 1st percentile
#: ignores callbacks delayed by host stalls shorter than the block.
CORE_CLOCK_BLOCK_FRAMES = 250


class Regime(str, Enum):
    """How a stream's samples sit in time; decides its NWB timing fields."""

    REGULAR = "regular"      # starting_time + rate
    IRREGULAR = "irregular"  # timestamps
    EVENT = "event"          # AnnotationSeries
    INTERVAL = "interval"    # TimeIntervals


class Mapping(NamedTuple):
    """One row of :data:`MAPPING`: where a producer's stream goes in the file."""

    regime: Regime
    container: str
    name: str        # "{name}": the producer's calibration name, else its device_id
    unit: str
    conversion: float
    add: Callable[["_Builder", ProducerEntry, "Mapping"], None]


@dataclass
class Report:
    fatal: list[str] = field(default_factory=list)
    advisory: list[str] = field(default_factory=list)


class BuildRefused(RuntimeError):
    """The session failed a fatal pre-build check."""

    def __init__(self, report: Report) -> None:
        super().__init__("; ".join(report.fatal))
        self.report = report


@dataclass
class _Session:
    manifest_path: Path
    manifest: AcquisitionManifest
    timing: dict
    cache: dict = field(default_factory=dict)

    @property
    def root(self) -> Path:
        return self.manifest_path.parent

    def frames(self, camera: ProducerEntry) -> tuple[list[dict], list[int]]:
        """:func:`_frames` for ``camera``, read once per session."""
        key = ("frames", camera.device_id)
        if key not in self.cache:
            self.cache[key] = _frames(self, camera)
        return self.cache[key]

    def core_clock(self, camera: ProducerEntry) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """``(core time, host minus core)`` per block of a Micro-Manager camera's frames.

        Micro-Manager stamps ``TimeReceivedByCore`` from the system wall clock, which
        time synchronisation keeps adjusting, while the host clock counts on the
        performance counter (:mod:`mesofield.clock`). Their offset is neither constant
        nor linear: on the rig it drifted 11.5 ppm, then bent by 300 ms within the hour
        after an NTP sync (2026-09-14). Each frame's dataqueue row also holds the host
        time its callback ran; a block's 1st percentile of host minus core is the
        offset seen by the callbacks that ran soonest. ``None`` for any other clock,
        or without dataqueue rows for the camera.
        """
        key = ("core_clock", camera.device_id)
        rel = self.timing["session_files"].get("dataqueue")
        if key not in self.cache:
            self.cache[key] = None
            if camera.time_basis.clock_source == "micromanager_core" and rel:
                if ("dataqueue",) not in self.cache:
                    self.cache[("dataqueue",)] = pd.read_csv(
                        self.path(rel), usecols=["push_unix_s", "device_ts", "device_id"],
                        dtype={"device_ts": str, "device_id": str},
                    )
                queue = self.cache[("dataqueue",)]
                rows = queue[queue["device_id"] == camera.device_id]
                if len(rows):
                    core = _core_unix(rows["device_ts"].to_list(), camera)
                    table = pd.DataFrame({"core": core, "offset": rows["push_unix_s"].to_numpy() - core})
                    blocks = table.groupby(np.arange(len(table)) // CORE_CLOCK_BLOCK_FRAMES)
                    self.cache[key] = (blocks["core"].median().to_numpy(), blocks["offset"].quantile(0.01).to_numpy())
        return self.cache[key]

    def path(self, rel: str) -> Path:
        return self.root / rel

    def producer(self, device_id: str) -> Optional[ProducerEntry]:
        return next((p for p in self.manifest.producers if p.device_id == device_id), None)

    def parameters(self) -> dict:
        rel = self.timing["session_files"].get("configuration")
        if rel is None:
            return {}
        table = pd.read_csv(self.path(rel), dtype=str, keep_default_na=False)
        return dict(zip(table["Parameter"], table["Value"]))

    def ttl_cameras(self) -> list[tuple[ProducerEntry, Optional[ProducerEntry]]]:
        return [
            (p, self.producer(p.calibration["frame_ttl"]["counter"]))
            for p in self.manifest.producers
            if p.device_type == "camera" and p.calibration.get("frame_ttl")
        ]


# --------------------------------------------------------------------------- #
# Raw readers
# --------------------------------------------------------------------------- #
def _frames(session: _Session, camera: ProducerEntry) -> tuple[list[dict], list[int]]:
    """Per-frame metadata records and ``[width, height]`` from a camera's sidecar."""
    doc = json.loads(session.path(camera.metadata_path).read_text(encoding="utf-8"))
    if "frames" in doc:  # CV2Writer.finish (self-driven capture loop)
        return doc["frames"], [int(doc["device"]["width"]), int(doc["device"]["height"])]
    records = [rec for recs in doc.values() for rec in recs]
    meta = records[0].get("camera_metadata", {}) if records else {}
    if "Width" in meta:
        return records, [int(meta["Width"]), int(meta["Height"])]
    return records, [int(camera.calibration["width"]), int(camera.calibration["height"])]


def _core_unix(stamps: list[str], camera: ProducerEntry) -> np.ndarray:
    """``TimeReceivedByCore`` strings as Unix seconds on Micro-Manager's own clock."""
    return pd.to_datetime(stamps, utc=True).as_unit("ns").asi8 / 1e9 + camera.time_basis.known_offset_s


def _receipt_unix(session: _Session, camera: ProducerEntry, records: list[dict]) -> np.ndarray:
    """Unix time each frame was received by software, on the host clock."""
    basis = camera.time_basis
    if "device_ts" in records[0]:  # self-driven capture loop
        stamps = np.array([rec["device_ts"] for rec in records], dtype=np.float64)
        if basis.clock_source == "monotonic_s":
            anchor = session.timing["clock_anchor"]
            return anchor["unix_s"] + (stamps - anchor["perf_counter_s"])
        return stamps + basis.known_offset_s
    core = _core_unix([rec.get("camera_metadata", rec)["TimeReceivedByCore"] for rec in records], camera)
    clock = session.core_clock(camera)
    if clock is None:
        return core
    at, offset = clock
    return core + np.interp(core, at, offset)


def _polls(session: _Session, counter: ProducerEntry) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative edge counts and read midpoints of the counter reads that returned promptly."""
    table = _rows(session, counter)
    table = table[table["t_read_post"] - table["t_read_pre"] <= POLL_READ_MAX_S]
    times = (table["t_read_pre"].to_numpy() + table["t_read_post"].to_numpy()) / 2
    return table["count"].to_numpy(), times


def _rows(session: _Session, producer: ProducerEntry) -> pd.DataFrame:
    return pd.read_csv(session.path(producer.output_path))


class _FrameEdges(NamedTuple):
    """A frame-TTL camera's frames placed on its counter's edges."""

    first_edge: int              # cumulative edge number of frame 0's exposure onset
    edges: int                   # edges counted over the whole recording
    missing: int                 # frames whose onset edge the counter never counted
    latency_s: Optional[float]   # median receipt latency minus exposure; None without an exposure
    edge_period_s: float
    timestamps: np.ndarray       # exposure onset of each frame, Unix seconds
    stale: int                   # leading frames exposed before the sequence restarted the camera


def _frame_edges(session: _Session, camera: ProducerEntry, counter: ProducerEntry) -> _FrameEdges:
    """Place each frame of a frame-TTL camera on its exposure-onset edge.

    A free-running camera pulses the counter while idle, and a sequence can open
    with frames exposed before it started, so frame 0 is not simply the first
    edge counted. It is the edge that puts the median receipt latency (receipt
    minus onset) nearest the camera's exposure time, the time a frame takes to
    exist once its exposure begins. A session without a recorded exposure time
    places frame 0 on the first edge. The camera hands over the frames it exposed
    before the sequence restarted it first; they arrive at least
    ``STALE_FRAME_PERIODS`` frames late and are counted as stale.
    """
    records, _ = session.frames(camera)
    receipt = _receipt_unix(session, camera, records)
    counts, times = _polls(session, counter)
    ppf = camera.calibration["frame_ttl"]["pulses_per_frame"]
    exposure = camera.calibration.get("exposure_s")
    offsets = ppf * np.arange(len(records))
    period = edge_period(counts, times)

    def latency(first: int) -> float:
        # Edge numbers count from 1: a candidate at or below 0 has no edge time (a missing edge), not a warning.
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.median(receipt - edge_times_from_polls(counts, times, first + offsets)) - exposure)

    first, latency_s = 1, None
    if exposure is not None:
        guess = 1 + int(round(latency(1) / period))
        first = min((guess - 1, guess, guess + 1), key=lambda edge: abs(latency(edge)))
        latency_s = latency(first)
    last = first + int(offsets[-1])
    missing = max(0, -((first - 1) // ppf)) + max(0, -((int(counts[-1]) - last) // ppf))
    with np.errstate(divide="ignore", invalid="ignore"):          # frames before edge 1 are missing (above)
        timestamps = edge_times_from_polls(counts, times, first + offsets)
    stale = 0
    if latency_s is not None:
        lag = receipt - timestamps
        late = lag - np.median(lag) > STALE_FRAME_PERIODS * ppf * period
        stale = int(np.argmax(~late)) if late[0] else 0
    return _FrameEdges(first, int(counts[-1]), missing, latency_s, period, timestamps, stale)


# --------------------------------------------------------------------------- #
# check
# --------------------------------------------------------------------------- #
def _load(target: str | Path, report: Report) -> Optional[_Session]:
    path = Path(target)
    path = path / "manifest.json" if path.is_dir() else path
    if not path.is_file():
        report.fatal.append(f"no manifest at {path}")
        return None
    try:
        manifest = AcquisitionManifest.read(path)
    except ValueError as exc:
        report.fatal.append(f"unreadable manifest {path}: {exc}")
        return None
    migrate = f"convert it with `{contract.MIGRATE_COMMAND} {path} --assume-tz <zone>`"
    if not contract.accepts(manifest.schema_version):
        report.fatal.append(
            f"schema_version {manifest.schema_version} is not major "
            f"{contract.ACCEPTED_SCHEMA_MAJOR}; {migrate}"
        )
        return None
    timing = manifest.extra.get(contract.EXTRA_KEY) or {}
    if timing.get("raw_format") != contract.RAW_FORMAT:
        report.fatal.append(
            f"raw_format {timing.get('raw_format')} is not {contract.RAW_FORMAT} "
            f"(a legacy session); {migrate}"
        )
        return None
    return _Session(path, manifest, timing)


def check(target: str | Path) -> Report:
    """Validate a session against the acquisition contract before building.

    ``target`` is a session directory (its ``manifest.json``) or a manifest path.
    """
    report = Report()
    session = _load(target, report)
    if session is None:
        return report

    for producer in session.manifest.producers:
        key = (producer.device_type, producer.data_type)
        if key not in MAPPING:
            report.fatal.append(
                f"{producer.device_id}: no NWB mapping for {key}; add a row to "
                "mesofield.data.nwb.MAPPING"
            )
        for rel in (producer.output_path, producer.metadata_path, *(s.path for s in producer.sidecars)):
            if rel is None:
                continue
            if not session.path(rel).is_file():
                report.fatal.append(f"{producer.device_id}: declared file {rel} does not exist")
            elif session.path(rel).stat().st_size == 0:
                report.fatal.append(f"{producer.device_id}: declared file {rel} is empty")
    if report.fatal:
        return report

    primary = session.timing.get("primary_device")
    ttl_ids = set()
    for camera, counter in session.ttl_cameras():
        ttl_ids.add(camera.device_id)
        if counter is None or counter.data_type != "ttl_edges":
            report.fatal.append(
                f"{camera.device_id}: frame_ttl counter "
                f"{camera.calibration['frame_ttl']['counter']!r} is not a declared ttl_edges stream"
            )
            continue
        n_frames = len(session.frames(camera)[0])
        if not n_frames:
            continue
        if _rows(session, counter).empty or not _polls(session, counter)[0][-1]:
            report.fatal.append(f"{camera.device_id}: {counter.device_id} counted no edges")
            continue
        placed = _frame_edges(session, camera, counter)
        limit = max(EDGE_MISMATCH_FATAL_FRAMES, EDGE_MISMATCH_FATAL_FRACTION * n_frames)
        if placed.missing:
            (report.fatal if placed.missing > limit else report.advisory).append(
                f"{camera.device_id}: {placed.missing} of {n_frames} frames have no exposure edge on "
                f"{counter.device_id} ({placed.edges} edges, frame 0 at edge {placed.first_edge}); "
                f"tolerance is {limit:g} frames"
            )
        if placed.latency_s is None:
            report.advisory.append(
                f"{camera.device_id}: no exposure time was recorded, so frame 0 is assumed to be "
                f"the first edge {counter.device_id} counted"
            )
        elif abs(placed.latency_s) > FRAME_EDGE_UNCERTAIN_PERIODS * placed.edge_period_s:
            report.advisory.append(
                f"{camera.device_id}: frame 0's edge is uncertain; the median receipt latency is "
                f"{placed.latency_s * 1e3:+.1f} ms from the exposure time"
            )

    for producer in session.manifest.producers:
        if producer.device_type == "camera":
            if not session.frames(producer)[0]:
                message = f"{producer.device_id}: recorded no frames"
                required = producer.device_id == primary or producer.device_id in ttl_ids
                (report.fatal if required else report.advisory).append(message)
        elif producer.file_type == "csv" and _rows(session, producer).empty:
            report.advisory.append(f"{producer.device_id}: recorded no samples")

    params = session.parameters()
    for key, label in (("species", "species"), ("DOB", "date of birth (DOB)")):
        if not params.get(key):
            report.advisory.append(f"{label} is not set for the subject (required by DANDI)")
    return report


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _fit_comment(t: np.ndarray, delta: np.ndarray) -> tuple[str, float]:
    slope, intercept = np.polyfit(t, delta, 1)
    residual = delta - (slope * t + intercept)
    comment = (
        f"linear fit, for convenience only: slope {slope * 1e6:.3f} ppm, "
        f"residual rms {residual.std() * 1e3:.3f} ms, span {t[-1] - t[0]:.1f} s"
    )
    return comment, slope * 1e6


_SEX = {"m": "M", "male": "M", "f": "F", "female": "F", "o": "O", "other": "O"}


class _Builder:
    def __init__(self, session: _Session, advisories: list[str]) -> None:
        self.session = session
        self.advisories = advisories
        self.frame_ttl: dict[str, dict] = {}
        self.aligned: dict[str, np.ndarray] = {}
        self.tz = timezone(timedelta(seconds=session.timing["clock_anchor"]["utc_offset_s"]))
        self.placed = {
            camera.device_id: _frame_edges(session, camera, counter)
            for camera, counter in session.ttl_cameras() if session.frames(camera)[0]
        }
        self.t0, self.t0_tier = self._resolve_t0()

    def _resolve_t0(self) -> tuple[float, str]:
        session = self.session
        for placed in self.placed.values():
            return float(placed.timestamps[0]), "first_frame_edge"
        primary = session.producer(session.timing.get("primary_device", ""))
        if primary is not None and primary.device_type == "camera":
            records, _ = session.frames(primary)
            return float(_receipt_unix(session, primary, records[:1])[0]), "first_primary_frame"
        self.advisories.append(
            "session t0 fell to the weakest tier: the procedure start time, not a "
            "hardware or frame event"
        )
        return session.manifest.started_at.timestamp(), "procedure_start"

    def name(self, producer: ProducerEntry, row: Mapping) -> str:
        return row.name.format(name=producer.calibration.get("name") or producer.device_id)

    def align(self, stream: str, unix_s: np.ndarray) -> np.ndarray:
        """``unix_s`` on the session timeline, kept as ``stream`` for the aligned timestamps CSV."""
        self.aligned[stream] = np.asarray(unix_s, dtype=np.float64) - self.t0
        return self.aligned[stream]

    def module(self, name: str, description: str):
        if name not in self.nwb.processing:
            self.nwb.create_processing_module(name, description)
        return self.nwb.processing[name]

    def timing_series(self, series: TimeSeries) -> None:
        self.module("timing", "Raw clock comparisons between devices and the host.").add(series)

    def drift_series(
        self, name: str, t_host: np.ndarray, delta: np.ndarray, description: str,
        nominal_rate_hz: Optional[float] = None,
    ) -> None:
        """Store a device-minus-host clock delta raw, with a linear summary in ``comments``.

        With ``nominal_rate_hz`` the device clock is a frame index at that rate, so
        the slope is mostly the camera's true rate error, reported as an implied
        frame rate rather than as drift.
        """
        comment, ppm = _fit_comment(t_host, delta)
        if nominal_rate_hz:
            comment += f"; implied frame rate {nominal_rate_hz * (1 + ppm * 1e-6):.4f} Hz"
        elif abs(ppm) > DRIFT_ADVISORY_PPM:
            self.advisories.append(f"{name}: clock drift {ppm:.1f} ppm exceeds {DRIFT_ADVISORY_PPM:g} ppm")
        self.timing_series(TimeSeries(
            name=name, data=delta, unit="s", timestamps=t_host - self.t0,
            description=description, comments=comment,
        ))

    def nwbfile(self) -> NWBFile:
        manifest = self.session.manifest
        identity = manifest.session
        params = self.session.parameters()
        subject_vars, _, _ = partition_parameters(params)
        dob = params.get("DOB")
        notes = self.session.timing["session_files"].get("notes")
        self.nwb = NWBFile(
            session_description=f"{identity.protocol or 'mesofield'} task-{identity.task}",
            identifier=f"{identity.subject}_{identity.session}_{manifest.content_hash()[:16]}",
            session_start_time=datetime.fromtimestamp(self.t0, tz=self.tz),
            session_id=f"ses-{identity.session}",
            experimenter=[identity.experimenter] if identity.experimenter else None,
            protocol=identity.protocol,
            notes=self.session.path(notes).read_text(encoding="utf-8") if notes else None,
            subject=Subject(
                subject_id=identity.subject,
                species=params.get("species") or None,
                sex=_SEX.get(params.get("sex", "").lower(), "U"),
                genotype=params.get("genotype") or None,
                date_of_birth=pd.to_datetime(dob).to_pydatetime().replace(tzinfo=self.tz) if dob else None,
                weight=f"{params['weight_g']} g" if params.get("weight_g") else None,
                description=json.dumps(subject_vars),
            ),
        )
        for producer in manifest.producers:
            row = MAPPING[(producer.device_type, producer.data_type)]
            row.add(self, producer, row)
        self._add_dataqueue_latency()
        self.nwb.add_scratch(DynamicTable.from_dataframe(
            pd.DataFrame({"parameter": list(params), "value": list(params.values())}),
            name="experiment_configuration",
            table_description="ExperimentConfig parameters for this run, as recorded in configuration.csv.",
        ))
        triggers = [
            s["trigger_command_unix_s"] for s in self.session.timing["streams"].values()
            if s.get("trigger_command_unix_s") is not None
        ]
        self.nwb.add_scratch(
            json.dumps({
                "builder": self.session.timing.get("builder", "mesofield.data.nwb"),
                "mesofield_version": _MESOFIELD_VERSION,
                "manifest": self.session.manifest_path.name,
                "manifest_sha256": manifest.content_hash(),
                "schema_version": manifest.schema_version,
                "raw_format": self.session.timing["raw_format"],
                "session_t0_unix_s": self.t0,
                "session_t0_tier": self.t0_tier,
                "clock_anchor": self.session.timing["clock_anchor"],
                "frame_ttl": self.frame_ttl,
                "trigger_to_first_edge_s": (
                    self.t0 - triggers[0]
                    if triggers and self.t0_tier == "first_frame_edge" else None
                ),
                "advisories": self.advisories,
            }, indent=2),
            name="provenance",
            description="How this file was built from the raw session.",
        )
        if self.advisories:
            self.nwb.add_scratch(
                "\n".join(self.advisories), name="advisories",
                description="Pre-build and build-time advisories: the session built, but check these.",
            )
        return self.nwb


    def _add_dataqueue_latency(self) -> None:
        rel = self.session.timing["session_files"].get("dataqueue")
        if rel is None:
            return
        queue = pd.read_csv(self.session.path(rel), usecols=["push_unix_s", "queue_latency_s"])
        if queue.empty:
            return
        self.timing_series(TimeSeries(
            name="dataqueue_latency", data=queue["queue_latency_s"].to_numpy(), unit="s",
            timestamps=queue["push_unix_s"].to_numpy() - self.t0,
            description="Dequeue minus receipt for every dataqueue row: how far the logger ran behind the devices.",
        ))


def aligned_timestamps_path(nwb_path: str | Path) -> Path:
    """The CSV :func:`build` writes beside ``nwb_path``."""
    nwb_path = Path(nwb_path)
    return nwb_path.with_name(f"{nwb_path.stem}_aligned_timestamps.csv")


def _aligned_table(aligned: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per frame or sample: its stream, its index in the raw file, its session time."""
    return pd.concat(
        [pd.DataFrame({"stream": stream, "index": np.arange(len(t)), "time_s": t}) for stream, t in aligned.items()]
        or [pd.DataFrame(columns=["stream", "index", "time_s"])],
        ignore_index=True,
    )


def build(target: str | Path) -> Path:
    """Check a session, then write ``sub-*_ses-*_task-*_<start>.nwb`` at its root.

    The same timeline goes to :func:`aligned_timestamps_path` beside it. Raises
    :class:`BuildRefused` when :func:`check` reports a fatal problem. Each file is
    written to a temporary sibling and moved into place only on success.
    """
    report = check(target)
    if report.fatal:
        raise BuildRefused(report)
    session = _load(target, Report())
    builder = _Builder(session, list(report.advisory))
    nwbfile = builder.nwbfile()
    identity = session.manifest.session
    stem = f"sub-{identity.subject}_ses-{identity.session}"
    if identity.task:
        stem += f"_task-{identity.task}"
    out = session.root / f"{stem}_{session.manifest.started_at:%Y%m%dT%H%M%S}.nwb"
    with atomic_path(out) as tmp:
        with NWBHDF5IO(str(tmp), "w") as io:
            io.write(nwbfile)
    with atomic_path(aligned_timestamps_path(out)) as tmp:
        _aligned_table(builder.aligned).to_csv(tmp, index=False, float_format="%.6f")
    return out


# --------------------------------------------------------------------------- #
# Streams
# --------------------------------------------------------------------------- #
_KIND = {
    TimestampKind.RECEIPT: "when software received each frame",
    TimestampKind.DERIVED: "exposure onsets interpolated from the frame-TTL edge counter",
}


def _add_camera(b: _Builder, camera: ProducerEntry, row: Mapping) -> None:
    records, dimension = b.session.frames(camera)
    if not records:
        return
    name = b.name(camera, row)
    receipt = _receipt_unix(b.session, camera, records)
    core_clock = b.session.core_clock(camera)
    if core_clock is not None and len(core_clock[0]) > 1:
        at, offset = core_clock
        b.drift_series(
            f"{name}_core_clock_delta", at + offset, -offset,
            "Micro-Manager's TimeReceivedByCore clock minus the host clock, per block of "
            f"{CORE_CLOCK_BLOCK_FRAMES} frames, from the frame callbacks that ran soonest. "
            "Receipt timestamps are moved onto the host clock by interpolating it.",
        )
    backend_ms = np.array([rec.get("backend_ms", np.nan) for rec in records], dtype=np.float64)
    if len(records) > 1 and np.all(np.isfinite(backend_ms)) and np.all(np.diff(backend_ms) > 0):
        b.drift_series(
            f"{name}_backend_clock_delta", receipt,
            (backend_ms - backend_ms[0]) / 1e3 - (receipt - receipt[0]),
            "Capture backend clock (CAP_PROP_POS_MSEC) minus host clock (retrieve return, "
            "receipt), relative to the first frame.",
        )
    kind, timestamps = TimestampKind.RECEIPT, receipt
    placed = b.placed.get(camera.device_id)
    if placed is not None:
        ttl = camera.calibration["frame_ttl"]
        timestamps = placed.timestamps
        kind = TimestampKind.DERIVED
        b.frame_ttl[camera.device_id] = {
            "counter": ttl["counter"], "pulses_per_frame": ttl["pulses_per_frame"],
            "exposure_s": camera.calibration.get("exposure_s"), "frames": len(records),
            "edges": placed.edges, "first_edge": placed.first_edge,
            "pre_roll_edges": placed.first_edge - 1,
            "post_roll_edges": placed.edges - (placed.first_edge + ttl["pulses_per_frame"] * (len(records) - 1)),
            "missing_frames": placed.missing,
            "stale_frames": placed.stale,
            "latency_minus_exposure_s": placed.latency_s,
        }
        b.timing_series(TimeSeries(
            name=f"{name}_receipt_latency", data=receipt - timestamps, unit="s",
            timestamps=timestamps - b.t0,
            description="Receipt time minus exposure time per frame: transfer latency, not drift.",
        ))
    start = placed.stale if placed is not None else 0
    if camera.sampling_rate_hz and len(records) - start > 1:
        index_s = np.arange(len(records) - start) / camera.sampling_rate_hz
        exposed = timestamps[start:]
        origin = (
            f"frame {start}; the frames before it were exposed before the sequence restarted the camera"
            if start else "the first frame"
        )
        b.drift_series(
            f"{name}_clock_delta", exposed, index_s - (exposed - exposed[0]),
            f"Camera clock (frame index / nominal rate) minus host clock ({_KIND[kind]}), "
            f"relative to {origin}.",
            nominal_rate_hz=camera.sampling_rate_hz,
        )
    device = b.nwb.create_device(name=camera.device_id, description=f"{camera.device_type} ({camera.file_type})")
    b.nwb.add_acquisition(ImageSeries(
        name=name, format="external", external_file=[camera.output_path],
        starting_frame=[0], dimension=dimension, timestamps=b.align(name, timestamps),
        device=device,
        description=f"Frames referenced in place. Timestamps: {kind.value}, {_KIND[kind]}.",
    ))


def _add_treadmill(b: _Builder, treadmill: ProducerEntry, row: Mapping) -> None:
    table = _rows(b.session, treadmill)
    if table.empty:
        return
    name = b.name(treadmill, row)
    host = table["timestamp"].to_numpy(dtype=np.float64)
    timeline = b.align(name, host)
    receipt = "Timestamps: receipt, when the host read each serial line."
    b.nwb.add_acquisition(TimeSeries(
        name=f"{name}_speed", data=table["speed"].to_numpy(), unit=row.unit,
        conversion=row.conversion, timestamps=timeline, description=receipt,
    ))
    b.nwb.add_acquisition(TimeSeries(
        name=f"{name}_distance", data=table["distance"].to_numpy(), unit="m",
        conversion=row.conversion, timestamps=timeline, description=receipt,
    ))
    device_s = table["device_us"].to_numpy(dtype=np.float64) / 1e6
    b.drift_series(
        f"{name}_clock_delta", host, (device_s - device_s[0]) - (host - host[0]),
        "Treadmill clock (device_us, sample time) minus host clock (serial read, "
        "receipt), relative to the first sample.",
    )


def _add_samples(b: _Builder, producer: ProducerEntry, row: Mapping) -> None:
    table = _rows(b.session, producer)
    if table.empty:
        return
    name = b.name(producer, row)
    b.nwb.add_acquisition(TimeSeries(
        name=name, data=pd.to_numeric(table["payload"]).to_numpy(),
        unit=row.unit, conversion=row.conversion,
        timestamps=b.align(name, table["timestamp"].to_numpy()),
        description="Timestamps: receipt, when the host read each sample.",
    ))


def _add_ttl_edges(b: _Builder, counter: ProducerEntry, row: Mapping) -> None:
    table = _rows(b.session, counter)
    counts = table["count"].to_numpy()
    times = (table["t_read_pre"].to_numpy() + table["t_read_post"].to_numpy()) / 2
    b.timing_series(TimeSeries(
        name=f"{counter.device_id}_read_duration",
        data=(table["t_read_post"] - table["t_read_pre"]).to_numpy(), unit="s",
        timestamps=times - b.t0,
        description="Host time spent in each counter read, which bounds when its count was sampled.",
    ))
    trigger = b.session.timing["streams"][counter.device_id].get("trigger_command_unix_s")
    if trigger is not None:
        b.nwb.add_acquisition(AnnotationSeries(
            name=f"{counter.device_id}_start_trigger", data=["DO start trigger pulse"],
            timestamps=[trigger - b.t0],
            description="Timestamp: command, when software wrote the start-trigger pulse.",
        ))
    name = b.name(counter, row)
    b.nwb.add_acquisition(TimeSeries(
        name=name, data=counts, unit=row.unit, timestamps=b.align(name, times),
        description=(
            "Cumulative rising edges on the NI counter, read once per poll. Timestamps "
            "are read midpoints; edges between two polls are not individually timed."
        ),
    ))


def _mouseportal_offset(b: _Builder, portal: ProducerEntry, samples: pd.DataFrame, anchor: dict) -> float:
    """Seconds to subtract from MousePortal's clock to reach the host clock.

    Joined on ``treadmill_device_us``: MousePortal had a treadmill sample
    ``treadmill_age`` before the frame that logged it, and the host recorded when
    it read that sample. With nothing to join, MousePortal's own anchor stands.
    """
    join = b.session.timing["streams"][portal.device_id]["join"]
    treadmill = b.session.producer(join["stream"])
    host = (
        _rows(b.session, treadmill)[["device_us", "timestamp"]].rename(columns={"timestamp": "host_s"})
        if treadmill is not None else pd.DataFrame(columns=["device_us", "host_s"])
    )
    matched = (
        samples.dropna(subset=[join["column"]])
        .merge(host.astype(float), left_on=join["column"], right_on="device_us")
        .sort_values("treadmill_age").drop_duplicates(join["column"]).sort_values("host_s")
    )
    if len(matched) < 2:
        b.advisories.append(
            f"{portal.device_id}: no treadmill samples to join on; placed on MousePortal's "
            f"own clock anchor (residual {anchor['anchor_residual'] * 1e3:.1f} ms)"
        )
        return 0.0
    delta = (matched["timestamp"] - matched["treadmill_age"] - matched["host_s"]).to_numpy()
    b.drift_series(
        f"{portal.device_id}_clock_delta", matched["host_s"].to_numpy(), delta,
        "MousePortal clock (frame start minus treadmill sample age) minus host clock "
        "(treadmill sample read), joined on treadmill_device_us; includes UDP forwarding latency.",
    )
    return float(np.median(delta))


def _add_mouseportal(b: _Builder, portal: ProducerEntry, row: Mapping) -> None:
    samples = _rows(b.session, portal)
    if samples.empty:
        return
    doc = json.loads(b.session.path(portal.metadata_path).read_text(encoding="utf-8"))
    files = {s.role: b.session.path(s.path) for s in portal.sidecars}
    offset = _mouseportal_offset(b, portal, samples, doc["clock"])
    shown = b.align(row.name, samples["flip_timestamp"].fillna(samples["timestamp"]).to_numpy() - offset)

    behavior = b.module("behavior", "Behavior recorded by stimulus devices.")
    position = SpatialSeries(
        name=f"{row.name}_position", data=samples["position"].to_numpy(), unit=row.unit,
        reference_frame="Distance along the MousePortal corridor from its start.",
        timestamps=shown,
        description="Timestamps: exposure, when each frame was presented (buffer flip).",
    )
    behavior.add(Position(spatial_series=position))
    for column in ("velocity", "effective_velocity"):
        behavior.add(TimeSeries(
            name=f"{row.name}_{column}", data=samples[column].to_numpy(), unit=f"{row.unit}/s",
            timestamps=position, description=doc["columns"]["samples"][column][1],
        ))

    trials = pd.read_csv(files["trials"])
    if not trials.empty:
        columns = [c for c in trials.columns if c not in ("start_timestamp", "end_timestamp", "duration")]
        text = trials[columns].select_dtypes("object").columns
        trials[text] = trials[text].fillna("")
        for column in columns:
            b.nwb.add_trial_column(name=column, description=doc["columns"]["trials"][column][1])
        for record in trials.to_dict("records"):
            b.nwb.add_trial(
                start_time=record["start_timestamp"] - offset - b.t0,
                stop_time=record["end_timestamp"] - offset - b.t0,
                **{c: record[c] for c in columns},
            )

    events = pd.read_csv(files["events"])
    if events.empty:
        return
    shown_events = events["flip_timestamp"].fillna(events["timestamp"]).to_numpy() - offset
    events["shown"] = b.align(f"{portal.device_id}_events", shown_events)
    b.nwb.add_acquisition(AnnotationSeries(
        name=f"{portal.device_id}_events", data=events["event"].astype(str).tolist(),
        timestamps=events["shown"].to_numpy(),
        description="MousePortal event tokens. Timestamps: presentation when the event was visible, else frame start.",
    ))
    itis = TimeIntervals(
        name="inter_trial_intervals",
        description="MousePortal inter-trial intervals: ITI_START to the next TRIAL_START, or the last frame.",
    )
    itis.add_column("block", "Block index of the trial the interval follows.")
    itis.add_column("trial", "Trial index, within its block, of the trial the interval follows.")
    itis.add_column("iti_target", "Drawn inter-trial interval length (s).")
    trial_starts = events.loc[events["event"] == "TRIAL_START", "shown"].to_numpy()
    for rec in events[events["event"] == "ITI_START"].itertuples():
        later = trial_starts[trial_starts > rec.shown]
        itis.add_interval(
            start_time=rec.shown, stop_time=later[0] if len(later) else shown[-1],
            block=int(rec.block), trial=int(rec.trial), iti_target=float(rec.value),
        )
    if len(itis):
        b.nwb.add_time_intervals(itis)


def _add_psychopy(b: _Builder, stimulus: ProducerEntry, row: Mapping) -> None:
    """PsychoPy components presented after the start keypress, on the session timeline.

    Component times count from ``expStart``; :func:`psychopy_t0` places the keypress.
    A component with no ``.stopped`` ends at the next event logged in its row.
    """
    table = pd.read_csv(b.session.path(stimulus.output_path))
    start_key = pd.Timestamp(psychopy_t0(table))
    if start_key.tzinfo is None:
        start_key = start_key.tz_localize(b.tz)
    rt = psychopy_keypress_rt(table)
    zero = start_key.timestamp() - b.t0 - rt

    times = [c for c in table.columns if c.endswith((".started", ".stopped"))]
    components = [c.removesuffix(".started") for c in times if c.endswith(".started")]
    carried = [c for c in ("trials.thisN", "movie_file", "description") if c in table]
    rows = []
    for index, record in table.iterrows():
        events = pd.to_numeric(record[times], errors="coerce").dropna().sort_values()
        for name in components:
            start = events.get(f"{name}.started")
            if start is None or start < rt:
                continue
            stop = events.get(f"{name}.stopped")
            if stop is None:
                later = events[events > start]
                stop = later.iloc[0] if len(later) else start
            rows.append({
                "start_time": zero + start, "stop_time": zero + stop,
                "component": name, "row": int(index),
                **{c: "" if pd.isna(record[c]) else str(record[c]) for c in carried},
            })
    if not rows:
        return
    intervals = TimeIntervals(
        name=row.name,
        description="PsychoPy components presented after the start keypress. Timestamps: exposure, PsychoPy flip times placed via expStart + key_resp.rt.",
    )
    intervals.add_column("component", "PsychoPy component name.")
    intervals.add_column("row", "Row of the PsychoPy CSV the component was logged in.")
    for column in carried:
        intervals.add_column(column.replace(".", "_"), f"PsychoPy column {column!r} of that row.")
    for record in sorted(rows, key=lambda r: r["start_time"]):
        intervals.add_interval(**{k.replace(".", "_"): v for k, v in record.items()})
    b.nwb.add_time_intervals(intervals)


#: (device_type, data_type) -> where the stream goes. A stream that does not fit
#: is a reviewed change to this table, never a per-session override.
MAPPING: dict[tuple[str, str], Mapping] = {
    ("camera", "frames"): Mapping(Regime.IRREGULAR, "acquisition", "{name}", "", 1.0, _add_camera),
    ("camera", "video"): Mapping(Regime.IRREGULAR, "acquisition", "{name}", "", 1.0, _add_camera),
    ("encoder", "treadmill"): Mapping(Regime.IRREGULAR, "acquisition", "treadmill", "m/s", 1e-3, _add_treadmill),
    ("encoder", "samples"): Mapping(Regime.IRREGULAR, "acquisition", "{name}", "counts", 1.0, _add_samples),
    ("nidaq", "ttl_edges"): Mapping(Regime.IRREGULAR, "acquisition", "{name}_edge_count", "edges", 1.0, _add_ttl_edges),
    ("stimulus", "corridor"): Mapping(Regime.INTERVAL, "trials", "corridor", "corridor units", 1.0, _add_mouseportal),
    ("stimulus", "psychopy"): Mapping(Regime.INTERVAL, "intervals", "stimulus_presentations", "", 1.0, _add_psychopy),
}
