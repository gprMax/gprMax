# Copyright (C) 2026: The University of Edinburgh, United Kingdom
#
# This file is part of gprMax and is distributed under the GNU General Public
# License, version 3 or (at your option) any later version.

"""STEP CAD assembly voxelisation for gprMax.

OpenCascade is imported only when a STEP file is inspected or converted, so
the optional toolbox does not affect normal gprMax imports.
"""

from importlib import import_module

__all__ = [
    "ConversionConfig",
    "ConversionResult",
    "CADMarker",
    "convert_step",
    "inspect_step",
    "load_markers",
    "translate_reference_geometry",
    "write_material_template",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = "converter"
    if name in {"CADMarker", "load_markers"}:
        module = "markers"
    if name == "translate_reference_geometry":
        module = "visualisation"
    return getattr(import_module(f".{module}", __name__), name)
