"""Timing assertions shared by the golden replay test and ``mesofield rig timing-check``.

Metrics are measured from a built NWB file. The limits, and the reason for each,
live in ``timing_bounds.yaml`` beside this module: tightening or loosening one is a
reviewed change to that file.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from pynwb import NWBHDF5IO

BOUNDS_PATH = Path(__file__).with_name("timing_bounds.yaml")
DEFAULT_BASELINE = Path(__file__).resolve().parents[2] / "rig" / "timing_baseline.csv"


@dataclass
class Result:
    metric: str
    value: float
    limit: str
    ok: bool


def measure(nwb_path: str | Path) -> dict[str, float]:
    """``{"<stream>:<metric>": value}`` for every timing quantity in the file."""
    with NWBHDF5IO(str(nwb_path), "r") as io:
        f = io.read()
        provenance = json.loads(f.scratch["provenance"].data)
        metrics = {"session:anchor_uncertainty_ms": provenance["clock_anchor"]["uncertainty_s"] * 1e3}
        for camera, ttl in provenance["frame_ttl"].items():
            metrics[f"{camera}:frame_edge_gap"] = ttl["missing_frames"]
            if ttl["latency_minus_exposure_s"] is not None:
                metrics[f"{camera}:frame_edge_latency_ms"] = ttl["latency_minus_exposure_s"] * 1e3
        timing = f.processing["timing"].data_interfaces if "timing" in f.processing else {}
        for name, series in timing.items():
            t, y = series.timestamps[:], series.data[:]
            # A core clock delta is the wall-clock correction applied to a camera's
            # receipts: its bends are time synchronisation, and how well they were
            # corrected shows in that camera's own clock delta.
            if name.endswith("_clock_delta") and not name.endswith("_core_clock_delta"):
                slope, intercept = np.polyfit(t, y, 1)
                residual = y - (slope * t + intercept)
                stream = name.removesuffix("_clock_delta")
                metrics[f"{stream}:clock_delta_ppm"] = slope * 1e6
                metrics[f"{stream}:clock_delta_residual_ms"] = residual.std() * 1e3
                metrics[f"{stream}:clock_delta_max_step_ms"] = np.abs(np.diff(residual)).max() * 1e3
            elif name.endswith("_receipt_latency"):
                metrics[f"{name.removesuffix('_receipt_latency')}:receipt_latency_p99_ms"] = np.percentile(y, 99) * 1e3
    return metrics


def evaluate(nwb_path: str | Path, tier: str) -> list[Result]:
    """Measure ``nwb_path`` and hold each metric to the ``tier`` section of the bounds.

    A bound keyed ``"<stream>:<metric>"`` applies to that stream only and takes
    precedence over a plain ``"<metric>"`` bound, which applies to every stream.
    """
    bounds = yaml.safe_load(BOUNDS_PATH.read_text(encoding="utf-8"))[tier]
    results, matched = [], set()
    for metric, value in measure(nwb_path).items():
        key = metric if metric in bounds else metric.split(":", 1)[1]
        rule = bounds.get(key)
        if rule is None:
            continue
        matched.add(key)
        ok = (
            rule.get("min", -math.inf) <= value <= rule.get("max", math.inf)
            and abs(value) <= rule.get("max_abs", math.inf)
        )
        results.append(Result(metric, float(value), _limit(rule), ok))
    for key, rule in bounds.items():
        if rule.get("required") and key not in matched:
            results.append(Result(key, math.nan, f"required; {_limit(rule)}", False))
    return results


def _limit(rule: dict) -> str:
    return ", ".join(f"{k} {rule[k]}" for k in ("min", "max", "max_abs") if k in rule)


def append_baseline(path: str | Path, nwb_path: str | Path, results: list[Result]) -> None:
    """Append one row per result to the tracked rig baseline CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(["checked_at", "nwb", "metric", "value", "limit", "ok"])
        for r in results:
            writer.writerow([stamp, Path(nwb_path).name, r.metric, r.value, r.limit, r.ok])
