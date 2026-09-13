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
