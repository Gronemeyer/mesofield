"""``mesofield-migrate`` — convert legacy sessions to the current acquisition contract."""

from __future__ import annotations

from pathlib import Path

import click


@click.command()
@click.argument("manifests", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--assume-tz", required=True, help="IANA time zone the rig clock used, e.g. America/New_York.")
def main(manifests, assume_tz):
    """Write MANIFEST.migrated.json beside each legacy MANIFEST.

    Build the result with `mesofield nwb build <MANIFEST>.migrated.json`.
    """
    from mesofield.migrate.legacy import migrate

    failed = False
    for manifest in manifests:
        try:
            out = migrate(manifest, assume_tz)
        except (ValueError, OSError, StopIteration) as exc:
            click.secho(f"skip  {manifest}: {exc or type(exc).__name__}", fg="red")
            failed = True
            continue
        click.secho(f"wrote {out}", fg="green")
    raise SystemExit(1 if failed else 0)
