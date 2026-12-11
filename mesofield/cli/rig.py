"""``mesofield rig`` — manage this machine's canonical hardware.yaml configs."""

from __future__ import annotations

from pathlib import Path

import click

from ._richhelp import RichGroup


@click.group('rig', cls=RichGroup)
def rig():
    """Manage this machine's canonical hardware.yaml configurations.

    A rig is a named hardware.yaml stored in this computer's OS config
    directory. `mesofield init` copies a rig into each new experiment so
    experiment folders stay self-contained.
    """


@rig.command('list')
def rig_list():
    """List the canonical rigs registered on this machine."""
    from mesofield.scaffold import rigs

    names = rigs.list_rigs()
    if not names:
        click.echo(f"No rigs registered. Store: {rigs.rigs_dir()}")
        click.echo("Add one with 'mesofield rig add' or 'mesofield rig new'.")
        return
    click.echo(f"Rigs in {rigs.rigs_dir()}:")
    for name in names:
        click.secho(f"  {name}", fg="cyan")
        try:
            devices = rigs.rig_devices(name)
        except Exception as exc:
            click.secho(f"      (could not read devices: {exc})", fg="red")
            continue
        if not devices:
            click.echo("      (no devices declared)")
        for dev_name, dev_type in devices:
            click.echo(f"      - {dev_name}  (type: {dev_type})")


@rig.command('add')
@click.argument('name')
@click.argument('path', type=click.Path(exists=True, dir_okay=False))
@click.option('--force', is_flag=True, help='Overwrite an existing rig.')
def rig_add(name, path, force):
    """Copy an existing hardware.yaml at PATH into the store as NAME."""
    from mesofield.scaffold import rigs

    try:
        dst = rigs.add_rig(name, Path(path), force=force)
    except FileExistsError as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1)
    except Exception as exc:
        click.secho(f"Failed to add rig: {exc}", fg="red")
        raise SystemExit(1)
    click.secho(f"Registered rig {name!r} at {dst}", fg="green")


@rig.command('new')
@click.argument('name')
@click.option('--force', is_flag=True, help='Overwrite an existing rig.')
def rig_new(name, force):
    """Scaffold a blank fill-out hardware template in the store as NAME."""
    from mesofield.scaffold import rigs

    try:
        dst = rigs.new_rig(name, force=force)
    except FileExistsError as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1)
    click.secho(f"Created rig template at {dst}", fg="green")
    click.echo("Edit it to declare this machine's real devices, then use it")
    click.echo(f"with 'mesofield init <dir> --rig {name}'.")


@rig.command('show')
@click.argument('name')
def rig_show(name):
    """Print the path and contents of rig NAME."""
    from mesofield.scaffold import rigs

    try:
        path = rigs._resolve_existing(name)
    except FileNotFoundError as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1)
    click.echo(f"# {path}")
    click.echo(path.read_text(encoding="utf-8"))


@rig.command('remove')
@click.argument('name')
def rig_remove(name):
    """Delete rig NAME from the store."""
    from mesofield.scaffold import rigs

    try:
        rigs.remove_rig(name)
    except FileNotFoundError as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1)
    click.secho(f"Removed rig {name!r}", fg="green")


@rig.command('timing-check')
@click.argument('experiment', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--duration', default=60, show_default=True, help='Recording length in seconds.')
@click.option('--session', default='timing', show_default=True, help='Session id for the check recording.')
@click.option('--baseline', type=click.Path(dir_okay=False, path_type=Path), default=None,
              help='CSV the measured metrics are appended to (default: rig/timing_baseline.csv).')
def rig_timing_check(experiment, duration, session, baseline):
    """Record EXPERIMENT on the rig, build its NWB, and assert the timing bounds.

    Every measured metric is appended to the tracked baseline file. A violated
    bound is a finding about the rig, and the command exits non-zero.
    """
    from mesofield.base import Procedure
    from mesofield.data import nwb, timing_check

    proc = Procedure(config=str(experiment), session=session, duration=duration)
    finished = proc.run_until_finished(timeout=duration + 120)
    proc.config.hardware.shutdown()
    if not finished or proc.manifest_path is None:
        click.secho("The recording did not finish; nothing to check.", fg="red")
        raise SystemExit(1)

    report = nwb.check(proc.manifest_path)
    for message in report.fatal:
        click.secho(f"FATAL     {message}", fg="red")
    for message in report.advisory:
        click.secho(f"advisory  {message}", fg="yellow")
    if report.fatal:
        raise SystemExit(1)

    out = nwb.build(proc.manifest_path)
    results = timing_check.evaluate(out, "rig")
    timing_check.append_baseline(baseline or timing_check.DEFAULT_BASELINE, out, results)
    for r in results:
        click.secho(f"{'ok  ' if r.ok else 'FAIL'}  {r.metric:<44} {r.value:>12.4f}  {r.limit}",
                    fg="green" if r.ok else "red")
    click.echo(f"NWB: {out}")
    if not all(r.ok for r in results):
        raise SystemExit(1)
