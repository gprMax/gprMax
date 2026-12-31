"""Resolve the physical meaning of grid-based sources and current probes."""

from copy import copy

from gprMax.user_objects.cmds_multiuse import (
    DiscretePlaneWaveVector,
    HertzianDipole,
    MagneticDipole,
    Rx,
    RxArray,
)

from .current_loop import CURRENTS


def prepare_reference_objects(
    objects: list, spacing: tuple[float, float, float], invariant_axis: int | None
) -> None:
    """Carry reference spacing through scans, studies and refinement pilots.

    The physical wave normal depends on the *case's* integer strides and a
    current loop follows its *moved* receiver. Resolve these after stepping.
    """
    prepare_dipoles(objects, spacing, invariant_axis)
    for index, obj in enumerate(objects):
        inferred_loop = (
            isinstance(obj, Rx)
            and obj.current_loop is None
            and obj.outputs is not None
            and any(field in CURRENTS for field in obj.outputs)
        )
        if inferred_loop or isinstance(obj, (DiscretePlaneWaveVector, RxArray)):
            prepared = copy(obj)
            prepared._dgtd_reference_spacing = spacing
            objects[index] = prepared


def prepare_dipoles(
    objects: list, spacing: tuple[float, float, float], invariant_axis: int | None
) -> None:
    """Replace dipoles in a private build list, leaving scene and waveform objects intact.

    The Yee electric source specifies current in A along one edge of the
    given xyz spacing in metres. The magnetic source already specifies a
    current moment in V m. A planar DG load integrates over area, so both
    moments are per unit length along the invariant axis. Only one Yee
    layer is active even when TE storage includes extra boundary layers.
    """
    thickness = 1.0 if invariant_axis is None else spacing[invariant_axis]
    for index, source in enumerate(objects):
        if not isinstance(source, (HertzianDipole, MagneticDipole)):
            continue
        if source.polarisation not in ("x", "y", "z"):
            raise ValueError("DGTD dipole polarisation must be x, y or z")
        electric = isinstance(source, HertzianDipole)
        length = spacing["xyz".index(source.polarisation)] if electric else 1.0
        dipole = copy(source)
        dipole._dgtd_moment_factor = length / thickness
        dipole._dgtd_scale = dipole._dgtd_moment_factor
        objects[index] = dipole
