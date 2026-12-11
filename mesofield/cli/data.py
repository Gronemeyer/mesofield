"""Data commands that need no hardware: ``mesofield synth`` and ``mesofield describe``.

``synth`` writes a synthetic session from a model (see :mod:`mesofield.synth`);
``describe`` summarizes any artifact of the pipeline in at most 40 lines (see
:mod:`mesokit_schema.summary`), adding the NWB builder's check for a session.
"""

from __future__ import annotations

import json
from pathlib import Path

import click


@click.command('synth')
@click.argument('experiment_dir', type=click.Path(file_okay=False, path_type=Path))
@click.option('--seed', default=0, show_default=True, help='Seed of the first session; session i uses seed + i.')
@click.option('--sessions', default=1, show_default=True, help='Number of sessions (ses-01, ses-02, ...).')
@click.option('--subject', default='SYN01', show_default=True)
@click.option('--task', default='align', show_default=True)
@click.option('--duration', 'duration_s', default=60.0, show_default=True, help='Seconds per session.')
def synth(experiment_dir, seed, sessions, subject, task, duration_s):
    """Write a deterministic synthetic experiment to EXPERIMENT_DIR (no hardware, no threads).

    The files match a rig session (widefield camera, NI frame-TTL counter,
    treadmill) and the known truth goes to EXPERIMENT_DIR/synth/. Next:
    ``mesofield nwb build <session>``.
    """
    from mesofield.synth import synthesize

    try:
        written = synthesize(experiment_dir, seed=seed, sessions=sessions, subject=subject, task=task,
                             duration_s=duration_s)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--duration") from exc
    for session in written:
        click.echo(f"wrote {session.session_dir}")
    click.secho(f"next: mesofield nwb build {written[0].session_dir}", fg="green")


@click.command('describe')
@click.argument('path', type=click.Path(exists=True, path_type=Path))
@click.option('--json', 'as_json', is_flag=True, help='The same facts as JSON.')
def describe(path, as_json):
    """Summarize PATH: an experiment folder, a session folder, a .nwb file or a dataset folder.

    For a session folder, the NWB builder's check runs too and its fatal and
    advisory counts are added.
    """
    from mesokit_schema import describe as describe_text
    from mesokit_schema import describe_data

    data = describe_data(path)
    check = None
    if data["kind"] == "session":
        from mesofield.data.nwb import check as nwb_check

        report = nwb_check(path)
        check = {"fatal": report.fatal, "advisory": report.advisory}
    if as_json:
        click.echo(json.dumps(data | ({"check": check} if check else {}), indent=2, default=str))
        return
    click.echo(describe_text(path))
    if check is not None:
        state = "FATAL" if check["fatal"] else "ok"
        click.echo(f"check       {state}: {len(check['fatal'])} fatal, {len(check['advisory'])} advisory"
                   + ("  (mesofield nwb check <session> lists them)" if check["fatal"] or check["advisory"] else ""))
