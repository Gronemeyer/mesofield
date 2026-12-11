"""Regenerate the Tier A golden session in ``timing_golden/``.

Records the mock rig (mock camera with a frame-TTL counter, mock treadmill) for
ten seconds. Replace it with a real rig session once the camera's exposure-out
TTL reaches the NI counter: copy the session tree here with its experiment.json
and hardware.yaml, then re-derive the ``golden`` bounds in
``mesofield/data/timing_bounds.yaml``.

    python tests/fixtures/make_timing_golden.py
"""

import json
import shutil
from pathlib import Path

import mesofield.devices.mocks  # noqa: F401
from mesofield.base import Procedure

HERE = Path(__file__).parent / "timing_golden"

RIG = """\
memory_buffer_size: 1000

camera:
  type: mock_camera
  primary: true
  width: 16
  height: 12
  frame_interval_ms: 20
  frame_ttl:
    counter: ttl
    pulses_per_frame: 2
  output:
    suffix: meso
    file_type: ome.tiff
    bids_type: func

ttl:
  type: mock_ttl_counter
  camera: camera
  pulses_per_frame: 2
  poll_interval: 0.01
  output:
    suffix: nidaq
    file_type: csv
    bids_type: beh

treadmill:
  type: mock_treadmill
  sample_interval_ms: 20
  output:
    suffix: treadmill
    file_type: csv
    bids_type: beh
"""

EXPERIMENT = {
    "Configuration": {"experimenter": "golden", "protocol": "TIMING_GOLDEN", "duration": 10},
    "Subjects": {"GOLD": {
        "session": "01", "task": "timing", "sex": "U", "species": "Mus musculus", "DOB": "2024-01-01",
    }},
}


def main() -> None:
    shutil.rmtree(HERE, ignore_errors=True)
    HERE.mkdir(parents=True)
    (HERE / "hardware.yaml").write_text(RIG)
    (HERE / "experiment.json").write_text(json.dumps(EXPERIMENT, indent=4))
    proc = Procedure(
        hardware=str(HERE / "hardware.yaml"),
        config=str(HERE / "experiment.json"),
        experiment_directory=str(HERE),
    )
    assert proc.run_until_finished(timeout=60)
    # save_json records the absolute experiment_dir; keep the fixture portable.
    (HERE / "experiment.json").write_text(json.dumps(EXPERIMENT, indent=4))
    print(f"golden session: {proc.manifest_path.parent}")


if __name__ == "__main__":
    main()
