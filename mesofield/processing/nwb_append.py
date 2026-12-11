"""Append derived analysis results to a built NWB file.

Each appender is a :class:`~mesofield.processing.ProcessorRunner`: calling it hashes
its inputs and writes a ``<tool_name>.process.json`` ProcessingManifest beside the
NWB. The NWB is never edited in place -- it is copied, appended to, and moved back
over the original only once the append has succeeded. Derived series link the
timestamps of the imaging series they were computed from instead of recomputing
the frame clock.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, ClassVar, Sequence

import h5py
import numpy as np
import pandas as pd
from hdmf.common import DynamicTable
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.behavior import PupilTracking
from pynwb.ophys import DfOverF, Fluorescence, ImageSegmentation, OpticalChannel, RoiResponseSeries

from mesofield.data.conventions import BASELINE_PERCENTILE, NEUROPIL_SCALE
from mesofield.processing.runner import ProcessorRunner
from mesofield.utils.atomic import atomic_path


class NWBAppender(ProcessorRunner):
    """Append to the NWB file given as the first input; the other inputs are the results.

    Subclasses set :attr:`module` and :attr:`owns` -- the objects the append creates
    in that processing module -- and implement :meth:`append`. An NWB that already
    holds any of them is refused unless ``force=True``, which replaces them.
    """

    module: ClassVar[str] = ""
    owns: ClassVar[tuple[str, ...]] = ()

    def append(self, nwbfile: NWBFile, sources: list[Path], **params: Any) -> None:
        raise NotImplementedError

    def run(self, inputs: Sequence[Path], *, force: bool = False, **params: Any) -> list[Path]:
        nwb_path, *sources = [Path(p) for p in inputs]
        with atomic_path(nwb_path) as tmp:
            shutil.copy2(nwb_path, tmp)
            with h5py.File(tmp, "a") as h5:
                present = [n for n in self.owns if f"processing/{self.module}/{n}" in h5]
                if present and not force:
                    raise FileExistsError(
                        f"{nwb_path.name} already holds processing/{self.module}/{present[0]}; "
                        "pass force=True to replace it"
                    )
                for name in present:
                    del h5[f"processing/{self.module}/{name}"]
            with NWBHDF5IO(str(tmp), "a") as io:
                nwbfile = io.read()
                self.append(nwbfile, sources, **params)
                io.write(nwbfile)
        return [nwb_path]


def _module(nwbfile: NWBFile, name: str, description: str):
    if name not in nwbfile.processing:
        nwbfile.create_processing_module(name, description)
    return nwbfile.processing[name]


def _frames(nwbfile: NWBFile, image_series: str, rows: int, source: Path):
    series = nwbfile.acquisition[image_series]
    if rows != len(series.timestamps):
        raise ValueError(
            f"{source.name} has {rows} frames but {image_series} has {len(series.timestamps)}"
        )
    return series


def _frame_rows(nwbfile: NWBFile, image_series: str, frames: np.ndarray, source: Path):
    """The image series and the timestamps of the frames a table's rows name.

    A table that covers every frame links the series timestamps. A table that
    starts later (mesomap drops ``skip_frames`` leading frames) gets the
    timestamps of its own frame numbers.
    """

    series = nwbfile.acquisition[image_series]
    count = len(series.timestamps)
    if len(frames) == 0 or frames.min() < 0 or frames.max() >= count:
        raise ValueError(
            f"{source.name} names frames {frames.min() if len(frames) else '-'}.."
            f"{frames.max() if len(frames) else '-'} but {image_series} has frames 0..{count - 1}"
        )
    if np.array_equal(frames, np.arange(count)):
        return series, series
    return series, np.asarray(series.timestamps[:], dtype=float)[frames]


def _imaging_plane(nwbfile: NWBFile, series, plane: dict):
    name = f"{series.name}_plane"
    if name in nwbfile.imaging_planes:
        return nwbfile.imaging_planes[name]
    return nwbfile.create_imaging_plane(
        name=name,
        optical_channel=OpticalChannel("channel", "Emission channel.", float(plane.get("emission_lambda", np.nan))),
        device=series.device,
        excitation_lambda=float(plane.get("excitation_lambda", np.nan)),
        indicator=plane.get("indicator", "unknown"),
        location=plane.get("location", "unknown"),
        description=f"Imaging plane of {series.name}.",
    )


class DlcPupilAppender(NWBAppender):
    """DeepLabCut pupil landmarks: a ``PupilTracking`` diameter and a ``dlc_keypoints`` table.

    Inputs: the NWB, then DeepLabCut output (``.h5`` or ``.csv``) with one row per
    frame of ``image_series``. The diameter is the mean distance across
    ``landmark_pairs`` whose points both reach ``confidence_threshold``,
    interpolated across frames with none, in millimetres via ``pixels_per_mm``.
    """

    tool_name = "dlc_pupil"
    tool_version = "0.1.0"
    module = "pupil"
    owns = ("PupilTracking", "dlc_keypoints")

    def append(
        self, nwbfile, sources, *, image_series="pupil", confidence_threshold=0.7,
        pixels_per_mm=53.6, landmark_pairs=((0, 1), (2, 3), (4, 5), (6, 7)),
    ):
        (source,) = sources
        points = (
            pd.read_hdf(source) if source.suffix in (".h5", ".hdf5")
            else pd.read_csv(source, header=[0, 1, 2], index_col=0)
        )
        points = points[points.columns.get_level_values(0)[0]]  # drop the scorer level
        series = _frames(nwbfile, image_series, len(points), source)
        bodyparts = list(dict.fromkeys(points.columns.get_level_values(0)))
        xy = np.stack([points[bp][["x", "y"]].to_numpy(float) for bp in bodyparts], axis=1)
        confident = np.stack([points[bp]["likelihood"].to_numpy(float) >= confidence_threshold for bp in bodyparts], axis=1)
        distances = np.stack([
            np.where(confident[:, a] & confident[:, b], np.linalg.norm(xy[:, a] - xy[:, b], axis=1), np.nan)
            for a, b in landmark_pairs
        ])
        counted = np.isfinite(distances).sum(axis=0)
        diameter_px = np.where(counted > 0, np.nansum(distances, axis=0) / np.maximum(counted, 1), np.nan)
        diameter = pd.Series(diameter_px).interpolate(limit_direction="both").to_numpy() / pixels_per_mm

        module = _module(nwbfile, self.module, "Pupil measurements derived from the pupil camera.")
        module.add(PupilTracking(time_series=TimeSeries(
            name="pupil_diameter", data=diameter, unit="mm", timestamps=series,
            description=f"Mean distance between confident DeepLabCut landmark pairs {list(landmark_pairs)}.",
        )))
        module.add(DynamicTable.from_dataframe(
            pd.DataFrame({
                f"{bp}_{coord}": points[bp][coord].to_numpy(float)
                for bp in bodyparts for coord in ("x", "y", "likelihood")
            }),
            name="dlc_keypoints",
            table_description=f"DeepLabCut landmarks for each frame of {image_series}, from {source.name}.",
        ))


class Suite2pAppender(NWBAppender):
    """suite2p ROIs, fluorescence and dF/F for an imaging series.

    Inputs: the NWB, then suite2p's ``F.npy``, whose plane directory also holds
    ``Fneu.npy``, ``iscell.npy`` and ``stat.npy``. dF/F is ``F - NEUROPIL_SCALE * Fneu`` against that
    trace's ``BASELINE_PERCENTILE``-th percentile. Keyword arguments beyond
    ``image_series`` describe the imaging plane when one is created.
    """

    tool_name = "suite2p"
    tool_version = "0.1.0"
    module = "ophys"
    owns = ("suite2p_segmentation", "Fluorescence", "DfOverF")

    def append(self, nwbfile, sources, *, image_series="mesoscope", **plane):
        (f_path,) = sources
        plane_dir = f_path.parent
        F = np.load(f_path)
        Fneu = np.load(plane_dir / "Fneu.npy")
        iscell = np.load(plane_dir / "iscell.npy")
        stat = np.load(plane_dir / "stat.npy", allow_pickle=True)
        series = _frames(nwbfile, image_series, F.shape[1], plane_dir)

        segmentation = ImageSegmentation(name="suite2p_segmentation")
        rois = segmentation.create_plane_segmentation(
            name="suite2p_rois", description=f"suite2p ROIs from {plane_dir.name}.",
            imaging_plane=_imaging_plane(nwbfile, series, plane),
        )
        rois.add_column("iscell", "suite2p classification: 1 for a cell.")
        rois.add_column("cell_probability", "suite2p classifier probability of a cell.")
        for roi, (is_cell, probability) in zip(stat, iscell):
            rois.add_roi(
                pixel_mask=list(zip(roi["xpix"].tolist(), roi["ypix"].tolist(), roi["lam"].tolist())),
                iscell=int(is_cell), cell_probability=float(probability),
            )
        module = _module(nwbfile, self.module, "Optical physiology derived from the imaging series.")
        module.add(segmentation)

        def region():
            return rois.create_roi_table_region(description="suite2p ROIs", region=list(range(len(stat))))

        corrected = F - NEUROPIL_SCALE * Fneu
        baseline = np.percentile(corrected, BASELINE_PERCENTILE, axis=1, keepdims=True)
        module.add(Fluorescence(roi_response_series=[
            RoiResponseSeries(name="F", data=F.T, unit="a.u.", rois=region(), timestamps=series,
                              description="suite2p ROI fluorescence."),
            RoiResponseSeries(name="Fneu", data=Fneu.T, unit="a.u.", rois=region(), timestamps=series,
                              description="suite2p neuropil fluorescence."),
        ]))
        module.add(DfOverF(roi_response_series=RoiResponseSeries(
            name="dff", data=((corrected - baseline) / baseline).T, unit="n.a.", rois=region(),
            timestamps=series,
            description=f"(F - {NEUROPIL_SCALE} Fneu - b) / b, b the {BASELINE_PERCENTILE}th percentile per ROI.",
        )))


class MesomapAppender(NWBAppender):
    """mesomap atlas-region traces with the region masks they were computed from.

    Inputs: the NWB, then ``*_traces.csv`` (a ``frame`` column and one column per
    region acronym) beside ``*_traces.mask.npy`` (a label image) and
    ``*_traces.regions.csv`` (``acronym``, ``mask_label``).
    """

    tool_name = "mesomap"
    tool_version = "0.1.0"
    module = "ophys"
    owns = ("mesomap_segmentation", "mesomap_fluorescence")

    def append(self, nwbfile, sources, *, image_series="mesoscope", **plane):
        (traces_path,) = sources
        traces = pd.read_csv(traces_path).sort_values("frame")
        mask = np.load(traces_path.with_suffix(".mask.npy"))
        labels = pd.read_csv(traces_path.with_suffix(".regions.csv")).set_index("acronym")["mask_label"]
        acronyms = [c for c in traces.columns if c != "frame"]
        series, timestamps = _frame_rows(nwbfile, image_series, traces["frame"].to_numpy(int), traces_path)

        segmentation = ImageSegmentation(name="mesomap_segmentation")
        regions = segmentation.create_plane_segmentation(
            name="mesomap_regions", description=f"Atlas regions from {traces_path.with_suffix('.mask.npy').name}.",
            imaging_plane=_imaging_plane(nwbfile, series, plane),
        )
        regions.add_column("acronym", "Atlas region acronym.")
        for acronym in acronyms:
            regions.add_roi(image_mask=(mask == labels[acronym]).astype(float), acronym=acronym)
        module = _module(nwbfile, self.module, "Optical physiology derived from the imaging series.")
        module.add(segmentation)
        module.add(Fluorescence(name="mesomap_fluorescence", roi_response_series=RoiResponseSeries(
            name="traces", data=traces[acronyms].to_numpy(float), unit="a.u.",
            rois=regions.create_roi_table_region(description="mesomap regions", region=list(range(len(acronyms)))),
            timestamps=timestamps, description=f"mesomap region traces from {traces_path.name}.",
        )))
