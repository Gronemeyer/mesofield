"""A synthetic mesofield session, written from a model: the same files a rig run writes, with a known truth.

:func:`synthesize` writes one experiment folder with one or more sessions in the
raw format :mod:`mesofield.data.nwb` builds from (``raw_format`` 1, the current
``mesokit-schema``), with no threads, devices or hardware, so the bytes depend
only on the seed. It is the input of the end-to-end test and of every workflow
notebook.

The rig it models is the one the NWB builder expects:

* ``meso``: the widefield camera, 40 Hz, 32x32 px OME-TIFF. Its exposure-out TTL
  pulses the NI counter once per frame (the Dhyana's measured ratio). Software
  receives each frame ``exposure_s + transfer_s`` (+ jitter) after its exposure
  starts, so frame *receipt* times run about 22 ms late; the builder places the
  frames on the counter's edges instead.
* ``ttl``: the NI counter, polled every 10 ms, read midpoints on the host clock.
* ``treadmill``: the encoder at 50 Hz on its own microsecond clock (20 ppm fast),
  read by the host 1-3 ms after each sample.

The animal runs in ``bouts`` (default 6). Two cortical regions follow running
speed: ``L_MOp`` strongly and ``L_VISp`` weakly, each ``response_lag_s`` (0.25 s)
after the speed changes. ``<experiment>/synth/<key>_truth.json`` records the
bout onsets on the session timeline (seconds from frame 0's exposure), the lag,
and the region label image (``<key>_labels.npy`` + ``<key>_regions.csv``), which
stands in for mesomap's atlas registration.

Python::

    from mesofield.synth import synthesize
    sessions = synthesize("synthetic-exp", seed=0, sessions=2)

Command line::

    mesofield synth synthetic-exp --seed 0 --sessions 2
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from mesokit_schema import (
    SCHEMA_VERSION,
    AcquisitionManifest,
    DataqueuePayloadSchema,
    ProducerEntry,
    SessionIdentity,
    TimeBasis,
)

from mesofield.data import contract

__all__ = ["SynthConfig", "SynthSession", "synthesize", "write_session"]

#: 2026-01-01 12:00:00 UTC: every synthetic session starts at this host time (plus one hour per session).
EPOCH_UNIX_S = 1767268800.0
UTC_OFFSET_S = -5 * 3600.0                       # the rig's local zone (EST) for file names and NWB start times
REGIONS = (("L_MOp", 1), ("L_VISp", 2))         # (acronym, mask label)


@dataclass(frozen=True)
class SynthConfig:
    """Every knob of the model. The defaults are the end-to-end test's session."""

    subject: str = "SYN01"
    session: str = "01"
    task: str = "align"
    seed: int = 0
    duration_s: float = 60.0
    # widefield camera
    frame_rate_hz: float = 40.0
    frame_shape: tuple[int, int] = (32, 32)
    exposure_s: float = 0.020
    transfer_s: float = 0.002
    transfer_jitter_s: float = 0.0005
    camera_rate_error_ppm: float = 5.0
    baseline_f: float = 1000.0
    pixel_noise: float = 8.0
    # NI counter
    poll_interval_s: float = 0.010
    # treadmill
    treadmill_rate_hz: float = 50.0
    treadmill_clock_ppm: float = 20.0
    # behavior and response
    bouts: int = 6
    bout_s: tuple[float, float] = (3.0, 5.0)
    run_speed_mm_s: float = 150.0
    response_lag_s: float = 0.25
    response_dff: dict = field(default_factory=lambda: {"L_MOp": 0.05, "L_VISp": 0.015})

    @property
    def key(self) -> str:
        return f"sub-{self.subject}_ses-{self.session}_task-{self.task}"


@dataclass(frozen=True)
class SynthSession:
    """Where :func:`write_session` put a session, and its truth."""

    session_dir: Path
    manifest: Path
    truth: Path
    labels: Path
    regions: Path
    tiff: Path


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
def _bout_count(cfg: SynthConfig) -> int:
    """``cfg.bouts``, or fewer when the recording is too short to give each one its slot."""
    room = cfg.bout_s[1] + 1.5
    fits = int((cfg.duration_s - 8.0) // room)
    if fits < 1:
        raise ValueError(f"a {cfg.duration_s:g} s session holds no bout; use a duration of at least {8.0 + room:g} s")
    return min(cfg.bouts, fits)


def _bout_onsets(cfg: SynthConfig, rng: np.random.Generator) -> np.ndarray:
    """Bout onsets in seconds from the first frame, spread over the recording with room around each."""
    bouts = _bout_count(cfg)
    slot = (cfg.duration_s - 8.0) / bouts
    return np.round(4.0 + slot * np.arange(bouts) + rng.uniform(0.0, slot - cfg.bout_s[1] - 1.0, bouts), 3)


def _speed(t: np.ndarray, onsets: np.ndarray, lengths: np.ndarray, peak: float) -> np.ndarray:
    """Running speed (mm/s): a smooth 0.3 s rise into each bout and a 0.5 s fall out of it."""
    speed = np.zeros_like(t)
    for onset, length in zip(onsets, lengths):
        rise = np.clip((t - onset) / 0.3, 0.0, 1.0)
        fall = np.clip(1.0 - (t - onset - length) / 0.5, 0.0, 1.0)
        speed = np.maximum(speed, peak * 0.5 * (1 - np.cos(np.pi * np.minimum(rise, fall))))
    return speed


def write_session(root: str | Path, cfg: SynthConfig = SynthConfig(), *, start_offset_s: float = 0.0) -> SynthSession:
    """Write one synthetic session under ``<root>/data/sub-<S>/ses-<N>/`` and its truth under ``<root>/synth/``."""
    import tifffile

    root = Path(root)
    rng = np.random.default_rng(cfg.seed)
    session_dir = root / "data" / f"sub-{cfg.subject}" / f"ses-{cfg.session}"
    if (session_dir / "manifest.json").exists():
        raise FileExistsError(f"{session_dir} already holds a session; synthesize into an empty folder")
    (session_dir / "func").mkdir(parents=True, exist_ok=True)
    (session_dir / "beh").mkdir(parents=True, exist_ok=True)

    u0 = EPOCH_UNIX_S + start_offset_s
    local = datetime.fromtimestamp(u0, tz=timezone(timedelta(seconds=UTC_OFFSET_S)))
    stem = f"{local:%Y%m%d_%H%M%S}_{cfg.key}"

    # -- clocks ------------------------------------------------------------- #
    started = u0 + 0.100                                   # procedure start
    trigger = u0 + 0.150                                   # DO start-trigger pulse (command)
    first_onset = trigger + 0.050                          # the camera's first exposure edge
    n_frames = int(round(cfg.duration_s * cfg.frame_rate_hz))
    period = 1.0 / (cfg.frame_rate_hz * (1 + cfg.camera_rate_error_ppm * 1e-6))
    onsets = first_onset + np.arange(n_frames) * period
    receipt = onsets + cfg.exposure_s + cfg.transfer_s + np.abs(rng.normal(0.0, cfg.transfer_jitter_s, n_frames))
    stopped = onsets[-1] + 0.100

    t_pre = trigger + np.arange(0.0, stopped - trigger, cfg.poll_interval_s) + rng.uniform(0, 0.001, 1)[0]
    t_pre = t_pre + rng.uniform(0.0, 0.0005, t_pre.size)
    t_post = t_pre + rng.uniform(1e-6, 3e-6, t_pre.size)
    counts = np.searchsorted(onsets, (t_pre + t_post) / 2, side="right")

    n_tread = int((stopped - started) * cfg.treadmill_rate_hz)
    device_s = np.arange(n_tread) / cfg.treadmill_rate_hz                     # the encoder's own clock
    sample_host = started + 0.020 + device_s / (1 + cfg.treadmill_clock_ppm * 1e-6)
    read_host = sample_host + rng.uniform(0.001, 0.003, n_tread)

    # -- behavior and cortex, on the session timeline (t = 0 at frame 0's exposure) -- #
    onsets_s = _bout_onsets(cfg, rng)
    lengths = np.round(rng.uniform(*cfg.bout_s, onsets_s.size), 3)
    tread_t = sample_host - first_onset
    speed = _speed(tread_t, onsets_s, lengths, cfg.run_speed_mm_s) + rng.normal(0.0, 2.0, n_tread).clip(-2, 2)
    speed = np.round(speed.clip(0.0, None), 3)
    distance = np.round(np.cumsum(speed) / cfg.treadmill_rate_hz, 3)

    frame_t = onsets - first_onset
    drive = _speed(frame_t - cfg.response_lag_s, onsets_s, lengths, 1.0)       # 0..1, lagged
    height, width = cfg.frame_shape
    labels = np.zeros(cfg.frame_shape, dtype=np.int32)
    labels[2:height - 2, 2:width // 2 - 1] = REGIONS[0][1]
    labels[2:height - 2, width // 2 + 1:width - 2] = REGIONS[1][1]
    stack = np.full((n_frames, height, width), cfg.baseline_f, dtype=np.float64)
    for acronym, label in REGIONS:
        gain = 1.0 + cfg.response_dff[acronym] * drive
        stack[:, labels == label] *= gain[:, None]
    stack += rng.normal(0.0, cfg.pixel_noise, stack.shape)
    stack = np.round(stack).clip(0, 65535).astype(np.uint16)

    # -- files -------------------------------------------------------------- #
    files = {
        "tiff": f"func/{stem}_meso.ome.tiff",
        "frames": f"func/{stem}_meso.ome.tiff_frame_metadata.json",
        "ttl": f"beh/{stem}_nidaq.csv",
        "treadmill": f"beh/{stem}_treadmill.csv",
        "dataqueue": f"beh/{stem}_dataqueue.csv",
        "configuration": f"{stem}_configuration.csv",
        "timestamps": f"{stem}_timestamps.csv",
    }
    ome_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"mesofield-synth/{cfg.key}/{cfg.seed}")
    tifffile.imwrite(session_dir / files["tiff"], stack, photometric="minisblack",
                     metadata={"UUID": f"urn:uuid:{ome_uuid}", "axes": "TYX"})

    def iso(unix: float) -> str:
        return datetime.fromtimestamp(round(unix, 6), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    frames = {"p0": [{"frame_index": i, "TimeReceivedByCore": iso(r)} for i, r in enumerate(receipt)]}
    (session_dir / files["frames"]).write_text(json.dumps(frames, indent=1), encoding="utf-8")

    pd.DataFrame({
        "timestamp": t_pre, "poll_seq": np.arange(t_pre.size), "t_read_pre": t_pre, "t_read_post": t_post,
        "count": counts,
    }).to_csv(session_dir / files["ttl"], index=False, float_format="%.7f")
    pd.DataFrame({
        "timestamp": read_host, "distance": distance, "speed": speed,
        "device_us": np.round(device_s * 1e6).astype(np.int64),
    }).to_csv(session_dir / files["treadmill"], index=False, float_format="%.7f")

    queue = pd.concat([
        pd.DataFrame({"device_ts": receipt, "device_id": "meso",
                      "payload": [json.dumps({"frame_index": i}) for i in range(n_frames)]}),
        pd.DataFrame({"device_ts": t_pre, "device_id": "ttl", "poll_seq": np.arange(t_pre.size),
                      "t_read_pre": t_pre, "t_read_post": t_post, "count": counts}),
        pd.DataFrame({"device_ts": read_host, "device_id": "treadmill", "distance": distance, "speed": speed,
                      "device_us": np.round(device_s * 1e6).astype(np.int64)}),
    ], ignore_index=True)
    queue.insert(0, "push_unix_s", queue["device_ts"] + rng.uniform(5e-6, 5e-5, len(queue)))
    queue = queue.sort_values(["push_unix_s"], kind="stable").reset_index(drop=True)
    latency = rng.uniform(2e-5, 2e-4, len(queue))
    queue.insert(1, "pop_unix_s", queue["push_unix_s"] + latency)
    queue.insert(2, "queue_latency_s", latency)
    queue.to_csv(session_dir / files["dataqueue"], index=False, float_format="%.7f")

    parameters = {
        "subject": cfg.subject, "session": cfg.session, "task": cfg.task, "experimenter": "synth",
        "protocol": "SYNTH_ALIGN", "duration": f"{cfg.duration_s:g}", "species": "Mus musculus", "sex": "F",
        "DOB": "2025-06-01", "genotype": "synthetic", "start_on_trigger": "True", "synth_seed": str(cfg.seed),
    }
    pd.DataFrame({"Parameter": list(parameters), "Value": list(parameters.values())}).to_csv(
        session_dir / files["configuration"], index=False)
    pd.DataFrame({
        "device_id": ["SYNTH_ALIGN", "meso", "ttl", "treadmill"],
        "started": [iso(started)] + [iso(trigger)] * 2 + [iso(started)],
        "stopped": [iso(stopped)] * 4,
    }).to_csv(session_dir / files["timestamps"], index=False)

    manifest = _manifest(cfg, files, started=started, stopped=stopped, trigger=trigger, u0=u0)
    manifest_path = manifest.write(session_dir / "manifest.json")

    # -- truth -------------------------------------------------------------- #
    truth_dir = root / "synth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    labels_path = truth_dir / f"{cfg.key}_labels.npy"
    regions_path = truth_dir / f"{cfg.key}_regions.csv"
    frame_times_path = truth_dir / f"{cfg.key}_frame_times.npy"
    np.save(labels_path, labels)
    np.save(frame_times_path, frame_t)
    pd.DataFrame({"acronym": [a for a, _ in REGIONS], "mask_label": [m for _, m in REGIONS]}).to_csv(
        regions_path, index=False)
    truth = {
        "key": cfg.key,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        "bout_onsets_s": onsets_s.tolist(),
        "bout_lengths_s": lengths.tolist(),
        "response_lag_s": cfg.response_lag_s,
        "receipt_minus_exposure_s": round(float(np.median(receipt - onsets)), 6),
        "frames": n_frames,
        "timeline": "seconds from frame 0's exposure onset (the NWB session t0)",
        "session_dir": str(session_dir.relative_to(root)),
        "labels": labels_path.name,
        "regions": regions_path.name,
        "frame_times": frame_times_path.name,
    }
    truth_path = truth_dir / f"{cfg.key}_truth.json"
    truth_path.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return SynthSession(session_dir, manifest_path, truth_path, labels_path, regions_path,
                        session_dir / files["tiff"])


def _manifest(cfg: SynthConfig, files: dict, *, started: float, stopped: float, trigger: float,
              u0: float) -> AcquisitionManifest:
    wall = TimeBasis(clock_source="wall_unix_s", epoch_unix_s=0.0)
    height, width = cfg.frame_shape
    producers = [
        ProducerEntry(
            device_id="meso", device_type="camera", data_type="frames", bids_type="func", file_type="ome.tiff",
            output_path=files["tiff"], metadata_path=files["frames"], sampling_rate_hz=cfg.frame_rate_hz,
            time_basis=wall,
            calibration={"name": "meso", "frame_ttl": {"counter": "ttl", "pulses_per_frame": 1},
                         "width": width, "height": height, "exposure_s": cfg.exposure_s},
        ),
        ProducerEntry(
            device_id="ttl", device_type="nidaq", data_type="ttl_edges", bids_type="beh", file_type="csv",
            output_path=files["ttl"], time_basis=wall,
            calibration={"camera": "meso", "pulses_per_frame": 1, "poll_interval": cfg.poll_interval_s},
            dataqueue_schema=DataqueuePayloadSchema(
                device_id="ttl", payload_format="dict",
                payload_fields={"poll_seq": "int", "t_read_pre": "float", "t_read_post": "float", "count": "int"},
                description="One row per counter poll; count is the cumulative rising-edge count since arm.",
            ),
        ),
        ProducerEntry(
            device_id="treadmill", device_type="encoder", data_type="treadmill", bids_type="beh", file_type="csv",
            output_path=files["treadmill"], sampling_rate_hz=cfg.treadmill_rate_hz, time_basis=wall,
            calibration={"sample_interval_ms": 1000.0 / cfg.treadmill_rate_hz},
            dataqueue_schema=DataqueuePayloadSchema(
                device_id="treadmill", payload_format="dict",
                payload_fields={"distance": "float", "speed": "float", "device_us": "int"},
                description="Encoder samples; device_us is the encoder's own clock.",
            ),
        ),
    ]
    return AcquisitionManifest(
        schema_version=SCHEMA_VERSION,
        mesofield_version=_version(),
        acquisition_complete=True,
        started_at=datetime.fromtimestamp(started, tz=timezone.utc),
        ended_at=datetime.fromtimestamp(stopped, tz=timezone.utc),
        session=SessionIdentity(subject=cfg.subject, session=cfg.session, task=cfg.task,
                                experimenter="synth", protocol="SYNTH_ALIGN"),
        producers=producers,
        notes=f"Synthetic session (mesofield.synth, seed {cfg.seed}); not a recording.",
        extra={contract.EXTRA_KEY: {
            "raw_format": contract.RAW_FORMAT,
            "clock_anchor": {"unix_s": u0, "perf_counter_s": 1000.0, "uncertainty_s": 1e-6,
                             "utc_offset_s": UTC_OFFSET_S},
            "primary_device": "meso",
            "streams": {
                "meso": {"timestamp_kind": "receipt", "clock": "wall_unix_s"},
                "ttl": {"timestamp_kind": "exposure", "clock": "wall_unix_s",
                        "poll_interval_s": cfg.poll_interval_s, "trigger_command_unix_s": trigger},
                "treadmill": {"timestamp_kind": "receipt", "clock": "wall_unix_s",
                              "device_clock": {"column": "device_us", "units": "us", "timestamp_kind": "exposure"}},
            },
            "session_files": {"configuration": files["configuration"], "timestamps": files["timestamps"],
                              "dataqueue": files["dataqueue"]},
            "synth": {"seed": cfg.seed, "model": "mesofield.synth"},
        }},
    )


def _version() -> str:
    try:
        from mesofield._version import __version__
    except Exception:  # pragma: no cover - a source tree without setuptools-scm metadata
        return "0.0.0+unknown"
    return __version__


def synthesize(
    root: str | Path,
    *,
    seed: int = 0,
    sessions: int = 1,
    subject: str = "SYN01",
    task: str = "align",
    duration_s: float = 60.0,
    config: Optional[SynthConfig] = None,
) -> list[SynthSession]:
    """Write *sessions* synthetic sessions of one subject into the experiment folder *root*.

    Session ``i`` (``ses-01``, ``ses-02``...) uses seed ``seed + i`` and starts one
    hour after the previous one. Also writes ``<root>/experiment.json``. Returns
    where each session went; ``mesofield nwb build <session_dir>`` is next.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    base = config or SynthConfig(subject=subject, task=task, duration_s=duration_s)
    out = []
    for i in range(sessions):
        cfg = replace(base, session=f"{i + 1:02d}", seed=seed + i)
        out.append(write_session(root, cfg, start_offset_s=3600.0 * i))
    experiment = {
        "Configuration": {"experimenter": "synth", "protocol": "SYNTH_ALIGN", "duration": base.duration_s,
                          "synthetic": True, "seed": seed},
        "Subjects": {base.subject: {"session": f"{sessions:02d}", "task": base.task, "sex": "F",
                                    "species": "Mus musculus", "DOB": "2025-06-01"}},
    }
    (root / "experiment.json").write_text(json.dumps(experiment, indent=4) + "\n", encoding="utf-8")
    return out
