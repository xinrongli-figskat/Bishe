from __future__ import annotations

from implant_lib.screw_source import VtkPedicleScrewSource as _ScrewSource


class VtkPedicleScrewSource(_ScrewSource):
    """Keep the screw designer's original rotation and translation defaults."""

    def __init__(self, legacy_defaults: bool = True):
        super().__init__(legacy_defaults=legacy_defaults)
