"""The acquisition contract between a recorded session and the NWB builder.

The ``AcquisitionManifest`` (mesokit-schema) is the boundary. Timing semantics
mesokit-schema does not model yet ride in ``manifest.extra["mesofield"]``:

``raw_format``
    Version of the raw file shapes. Bump it whenever a producer's files change.
``clock_anchor``
    :func:`mesofield.clock.anchor` for the run.
``streams``
    ``{device_id: device.timing_metadata()}`` -- each stream's timestamp kind
    and clock.
``session_files``
    Session-level files (configuration, dataqueue, notes), relative to the
    session root.
"""

from mesokit_schema.compat import MAJOR, is_compatible

EXTRA_KEY = "mesofield"
RAW_FORMAT = 1
#: The builder reads every manifest whose ``schema_version`` has this major
#: (the suite's same-major rule, :mod:`mesokit_schema.compat`).
ACCEPTED_SCHEMA_MAJOR = MAJOR
MIGRATE_COMMAND = "mesofield-migrate"


def accepts(schema_version: str) -> bool:
    """True when the builder reads a manifest of *schema_version* (same major as mesokit-schema)."""
    return is_compatible(schema_version, major=ACCEPTED_SCHEMA_MAJOR)
