"""Active excitations for coupled radiation and modal measurements."""

from gprMax.ntff.interface import active_yee_drive
from gprMax.user_objects import cmds_multiuse as multi

from .plane_wave import PLANE_WAVES

_POINT_DRIVES = (
    multi.HertzianDipole,
    multi.MagneticDipole,
    multi.VoltageSource,
    multi.TransmissionLine,
    multi.MagneticFrillSource,
)
_DRIVES = (*_POINT_DRIVES, multi.NetworkExcitation, multi.EigenmodeExcitation)


def active_drives(children, waveforms, *, include_planes=False):
    """Use the case-bound scales and ignore zero-amplitude terminations."""
    terminals = None
    for obj in children:
        if not isinstance(obj, _DRIVES) and not (include_planes and isinstance(obj, PLANE_WAVES)):
            continue
        key = obj.kwargs.get("waveform_id", obj.kwargs.get("waveform"))
        wave = waveforms.get(key) if waveforms is not None else None
        if not getattr(obj, "_dgtd_scale", 1.0) or not getattr(wave, "amp", 1.0):
            continue
        if isinstance(obj, multi.NetworkExcitation):
            if terminals is None:
                terminals = {t.ID: t for t in children if isinstance(t, multi.NetworkTerminal)}
            # Only the excitation makes a passive terminal a radiator.
            yield terminals.get(obj.terminal_id, obj)
        else:
            yield obj


def has_patch_drive(grid, waveforms, *, exclude=None):
    """Find a drive on a DGTD subgrid other than the one being measured."""
    for region in grid.dgtd_regions:
        if region is exclude:
            continue
        # A scheduled port change belongs only to the currently bound subgrid.
        children = region.runtime_children
        if region is grid.dgtd_region:
            children = getattr(grid, "dgtd_case_children", children)
        if any(active_drives(children, waveforms, include_planes=True)):
            return True
    return False


def has_yee_drive(grid, waveforms, *, include_planes=True):
    """Check the actual source bindings on one Yee grid."""
    for sources in (
        grid.voltagesources,
        grid.hertziandipoles,
        grid.magneticdipoles,
        grid.transmissionlines,
        grid.magneticfrillsources,
        (terminal for terminal in grid.networkterminals if terminal.excited),
        grid.discreteplanewaves if include_planes else (),
        grid.eigenmodesources,
        grid.eigenmodeexcitations,
    ):
        if any(active_yee_drive(source, waveforms) for source in sources):
            return True
    return False


def has_external_drive(grid, waveforms, *, host_monitor=False):
    """Check all drives outside the measuring region after binding the study case."""
    return (
        getattr(grid, "dgtd_hsg_driven", False)
        or has_patch_drive(grid, waveforms, exclude=None if host_monitor else grid.dgtd_region)
        or has_yee_drive(grid, waveforms, include_planes=not host_monitor)
    )


def check_enclosure(surface, drives, axes=(0, 1, 2), *, op=None):
    """Use the completed bounds after symmetry and the physical position after scanning."""
    if surface.omit_faces:
        return
    for obj in drives:
        if not isinstance(obj, (*_POINT_DRIVES, multi.NetworkTerminal)):
            continue
        from .terminal import terminal_bounds

        points = terminal_bounds(op, obj)
        if any(
            not surface.lower_bound[d] < point[d] < surface.upper_bound[d]
            for point in points
            for d in axes
        ):
            raise ValueError(
                f"Closed DGTD NTFF surface {surface.ID!r} must strictly enclose "
                f"{type(obj).__name__} at {points}"
            )
