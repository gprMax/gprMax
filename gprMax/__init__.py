# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""
======
gprMax
======

Electromagnetic wave propagation simulation software.

"""

from importlib import import_module as _import_module

from ._version import __version__


# Standalone CAD and command-line tools should not initialize a simulation.
# Keep the public names visible to dir(), help() and star imports.
_MODULES = {
    "config": ("config",),
    "cad": ("cad", "CADGeometry"),
    "convergence": ("Convergence",),
    "dgtd.user_objects": (
        "DGTDDomain",
        "DGTDHPRefinement",
        "DGTDMesh",
        "DGTDMeshRefinement",
        "DGTDSolver",
        "GmshGeometry",
        "SubGridDGTD",
    ),
    "eigenmode_config": ("EigenmodeTrackingConfig",),
    "gprMax": ("run",),
    "ntff": (
        "ExperimentalMask",
        "SymmetryCompletion",
        "evaluate_saved_surface_dft",
        "spherical_observation_points",
    ),
    "scene": ("Scene",),
    "studies": (
        "ArrayCodebook",
        "ArrayFarFieldResult",
        "ArrayState",
        "ArrayStateResult",
        "EigenmodeStudy",
        "EigenmodeStudyResult",
        "EmbeddedFarFieldBank",
        "EmbeddedFarFieldSpec",
        "GPRStudy",
        "ModalWeight",
        "ObjectState",
        "PlaneWaveStudy",
        "PortStudy",
        "PortStudyResult",
        "SourceStudy",
        "Study",
        "StudyCase",
        "combine_embedded_modal_responses",
        "modal_array_weights",
    ),
    "subgrids.user_objects": ("SubGridHSG",),
    "user_objects.cmds_geometry.add_grass": ("AddGrass",),
    "user_objects.cmds_geometry.add_surface_roughness": ("AddSurfaceRoughness",),
    "user_objects.cmds_geometry.add_surface_water": ("AddSurfaceWater",),
    "user_objects.cmds_geometry.box": ("Box",),
    "user_objects.cmds_geometry.cone": ("Cone",),
    "user_objects.cmds_geometry.cylinder": ("Cylinder",),
    "user_objects.cmds_geometry.cylindrical_sector": ("CylindricalSector",),
    "user_objects.cmds_geometry.edge": ("Edge",),
    "user_objects.cmds_geometry.ellipsoid": ("Ellipsoid",),
    "user_objects.cmds_geometry.fractal_box": ("FractalBox",),
    "user_objects.cmds_geometry.geometry_objects_read": ("GeometryObjectsRead",),
    "user_objects.cmds_geometry.helix": ("Helix",),
    "user_objects.cmds_geometry.magnetic_edge": ("MagneticEdge",),
    "user_objects.cmds_geometry.plate": ("Plate",),
    "user_objects.cmds_geometry.sphere": ("Sphere",),
    "user_objects.cmds_geometry.thin_wire": ("ThinWire",),
    "user_objects.cmds_geometry.triangle": ("Triangle",),
    "user_objects.cmds_multiuse": (
        "PMLCFS",
        "AddDebyeDispersion",
        "AddDrudeDispersion",
        "AddLorentzDispersion",
        "DiscretePlaneWaveAngles",
        "DiscretePlaneWaveAxial",
        "DiscretePlaneWaveVector",
        "EigenmodeBand",
        "EigenmodeExcitation",
        "EigenmodePort",
        "ExcitationFile",
        "HertzianDipole",
        "MagneticDipole",
        "MagneticFrillSource",
        "Material",
        "MaterialCrim",
        "MaterialDensity",
        "MaterialFromDatabase",
        "MaterialList",
        "MaterialRange",
        "NetworkExcitation",
        "NetworkTerminal",
        "PMLSlab",
        "PlaneWave",
        "RationalNetwork",
        "Rx",
        "RxArray",
        "SoilPeplinski",
        "SurfaceImpedance",
        "SymmetryBoundary",
        "TransmissionLine",
        "VirtualWaveguide",
        "VoltageSource",
        "Waveform",
    ),
    "user_objects.cmds_output": (
        "SAR",
        "DGTDVolumeDFT",
        "EigenmodeFieldOutput",
        "GeometryObjectsWrite",
        "GeometryView",
        "KSIRAntennaPorts",
        "KSIRFarField",
        "KSIRFarFieldArray",
        "KSIRFrequencyRx",
        "KSIRFrequencyRxArray",
        "KSIRFrequencyRxSpherical",
        "KSIRFrequencyTransform",
        "KSIRTimeRx",
        "KSIRTimeRxArray",
        "KSIRTimeRxSpherical",
        "NetworkPort",
        "NTFFAntennaPorts",
        "NTFFFarField",
        "NTFFFarFieldArray",
        "NTFFFrequencyTransform",
        "NTFFLayeredBackground",
        "NTFFLayeredFrequencyTransform",
        "NTFFLayeredTimeFarField",
        "NTFFLayeredTimeFarFieldArray",
        "NTFFLayeredTimeTransform",
        "NTFFSurface",
        "NTFFTimeFarField",
        "NTFFTimeFarFieldArray",
        "Radiometry",
        "Snapshot",
    ),
    "user_objects.cmds_singleuse": (
        "Discretisation",
        "DispersiveAveraging",
        "Domain",
        "DomainMode",
        "MagneticAveraging",
        "OMPThreads",
        "OutputDir",
        "PMLFormulation",
        "PMLProps",
        "PMLThickness",
        "RxSteps",
        "SrcSteps",
        "TimeStepStabilityFactor",
        "TimeWindow",
        "Title",
    ),
}
_EXPORTS = {name: module for module, names in _MODULES.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _import_module(f".{_EXPORTS[name]}", __name__)
    value = module if name in ("config", "cad") else getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
