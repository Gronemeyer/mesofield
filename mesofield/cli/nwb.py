"""``mesofield nwb`` — check recorded sessions and build NWB files from them."""

from __future__ import annotations

from pathlib import Path

import click

from ._richhelp import RichGroup


@click.group('nwb', cls=RichGroup)
def nwb():
    """Check recorded sessions and build analysis-ready NWB files."""


def _check(session: Path):
    from mesofield.data.nwb import check

    report = check(session)
    for message in report.fatal:
        click.secho(f"FATAL     {message}", fg="red")
    for message in report.advisory:
        click.secho(f"advisory  {message}", fg="yellow")
    if report.fatal:
        raise SystemExit(1)


@nwb.command('check')
@click.argument('session', type=click.Path(exists=True, path_type=Path))
def check_cmd(session):
    """Check SESSION (a session directory or manifest) against the acquisition contract."""
    _check(session)
    click.secho("OK: the session can be built", fg="green")


@nwb.command('build')
@click.argument('session', type=click.Path(exists=True, path_type=Path))
def build_cmd(session):
    """Build an NWB file at the root of SESSION (a session directory or manifest)."""
    from mesofield.data.nwb import build

    _check(session)
    click.secho(f"Wrote {build(session)}", fg="green")


@nwb.group('append', cls=RichGroup)
def append():
    """Append analysis results to a built NWB file (replaced only once the append succeeds)."""


_NWB_FILE = click.argument('nwb_file', type=click.Path(exists=True, dir_okay=False, path_type=Path))
_FORCE = click.option('--force', is_flag=True, help='Replace results a previous append added.')
_PLANE = [
    click.option('--image-series', default='mesoscope', show_default=True, help='Imaging series the results came from.'),
    click.option('--indicator', default='unknown', show_default=True, help='Calcium indicator, for a new imaging plane.'),
    click.option('--location', default='unknown', show_default=True, help='Imaged location, for a new imaging plane.'),
]


def _plane_options(command):
    for option in reversed(_PLANE):
        command = option(command)
    return command


def _append(runner, nwb_file: Path, source: Path, force: bool, **params) -> None:
    try:
        outputs, _manifest = runner([nwb_file, source], force=force, **params)
    except FileExistsError as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1)
    click.secho(f"Appended {runner.tool_name} to {outputs[0]}", fg="green")


@append.command('dlc')
@_NWB_FILE
@click.argument('dlc_output', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--image-series', default='pupil', show_default=True, help='Imaging series the landmarks were tracked on.')
@_FORCE
def append_dlc(nwb_file, dlc_output, image_series, force):
    """Append DeepLabCut pupil landmarks from DLC_OUTPUT (.h5 or .csv)."""
    from mesofield.processing.nwb_append import DlcPupilAppender

    _append(DlcPupilAppender(), nwb_file, dlc_output, force, image_series=image_series)


@append.command('suite2p')
@_NWB_FILE
@click.argument('f_npy', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_plane_options
@_FORCE
def append_suite2p(nwb_file, f_npy, image_series, indicator, location, force):
    """Append suite2p ROIs, fluorescence and dF/F from F_NPY (its plane directory holds the rest)."""
    from mesofield.processing.nwb_append import Suite2pAppender

    _append(Suite2pAppender(), nwb_file, f_npy, force,
            image_series=image_series, indicator=indicator, location=location)


@append.command('mesomap')
@_NWB_FILE
@click.argument('traces', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_plane_options
@_FORCE
def append_mesomap(nwb_file, traces, image_series, indicator, location, force):
    """Append mesomap region traces and masks (TRACES: *_traces.csv beside its .mask.npy and .regions.csv)."""
    from mesofield.processing.nwb_append import MesomapAppender

    _append(MesomapAppender(), nwb_file, traces, force,
            image_series=image_series, indicator=indicator, location=location)
