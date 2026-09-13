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

EXTRA_KEY = "mesofield"
RAW_FORMAT = 1
ACCEPTED_SCHEMA_VERSIONS = frozenset({"0.4.0"})
MIGRATE_COMMAND = "mesofield-migrate"
