"""Compatibility imports for planning.biomechanics.hu_mechanical_score."""

from planning.biomechanics.hu_mechanical_score import *

# Preserve the historical vtk attribute without loading it for named score imports.
__all__ = [name for name in globals() if not name.startswith("_")] + ["vtk"]


def __getattr__(name):
    if name == "vtk":
        import vtk
        return vtk
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"vtk"})
