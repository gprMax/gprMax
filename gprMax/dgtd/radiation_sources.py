"""Active excitations for coupled radiation and modal measurements."""

import numpy as np

from gprMax.ntff.interface import _box_enters_through_open_face, active_yee_drive
from gprMax.ports import frequency_subset_indices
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


def active_drives(children, waveforms, *, include_planes=False, waveform_id=None):
    """Use the case-bound scales and ignore zero-amplitude terminations."""
    terminals = None
    for obj in children:
        if not isinstance(obj, _DRIVES) and not (include_planes and isinstance(obj, PLANE_WAVES)):
            continue
        key = obj.kwargs.get("waveform_id", obj.kwargs.get("waveform"))
        if waveform_id is not None and key != waveform_id:
            continue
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


def has_nonmodal_drive(children, waveforms):
    """Only a live source outside the modal channels changes a column into active S."""
    return any(
        not isinstance(obj, multi.EigenmodeExcitation)
        for obj in active_drives(children, waveforms, include_planes=True)
    )


def check_antenna_drives(association, frequencies, ports, drives, *, external=False):
    """Require a complete set of measured ports for normalized radiation."""
    if external or any(isinstance(d, (multi.HertzianDipole, multi.MagneticDipole)) for d in drives):
        raise ValueError("DGTD antenna gain cannot be normalised with active non-port or external sources")
    requested = association.port_ids
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("DGTD antenna normalization requires a nonempty list of distinct ports")
    for obj in drives:
        if isinstance(obj, multi.NetworkTerminal) and (
            obj.ID not in requested or ports is not None and not any(
                p.line is None and p.port_id == obj.ID and p.output is not None for p in ports.networks
            )
        ):
            raise ValueError(f"DGTD antenna gain requires a NetworkPort for excited terminal {obj.ID!r}")
    if ports is None:
        return
    identifiers = [p.name.rsplit("/", 1)[-1] for p in ports.lumped]
    identifiers.extend(p.port_id for p in ports.networks if p.output is not None)
    for p in ports.modal:
        identifiers.append(f"port{p.number}")
        frequency_subset_indices(p.band.dft_frequencies, frequencies)
    check_port_ids(requested, identifiers)


def check_port_ids(requested, available):
    if len(set(available)) != len(available):
        raise ValueError("DGTD antenna port IDs are ambiguous across port types")
    missing = set(available) - set(requested)
    unknown = set(requested) - set(available)
    if missing:
        raise ValueError(f"DGTD antenna gain must include every physical port, missing {sorted(missing)}")
    if unknown:
        raise ValueError(f"Unknown DGTD antenna ports {sorted(unknown)}")


def has_patch_drive(grid, waveforms, *, exclude=None, waveform_id=None):
    """Find a drive on a DGTD subgrid other than the one being measured."""
    for region in getattr(grid, "dgtd_regions", ()):
        if region is exclude:
            continue
        # A scheduled port change belongs only to the currently bound subgrid.
        children = region.runtime_children
        if region is getattr(grid, "dgtd_region", None):
            children = getattr(grid, "dgtd_case_children", children)
        if any(active_drives(children, waveforms, include_planes=True, waveform_id=waveform_id)):
            return True
    return False


def has_yee_drive(grid, waveforms, *, include_planes=True, include_modal=True):
    """Check the actual source bindings on one Yee grid."""
    for sources in (
        getattr(grid, "voltagesources", ()),
        getattr(grid, "hertziandipoles", ()),
        getattr(grid, "magneticdipoles", ()),
        getattr(grid, "transmissionlines", ()),
        getattr(grid, "magneticfrillsources", ()),
        (terminal for terminal in getattr(grid, "networkterminals", ()) if terminal.excited),
        getattr(grid, "discreteplanewaves", ()) if include_planes else (),
        getattr(grid, "eigenmodesources", ()) if include_modal else (),
        getattr(grid, "eigenmodeexcitations", ()) if include_modal else (),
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


def check_enclosure(surface, drives, axes=(0, 1, 2), *, op=None, planes=()):
    """Use the completed bounds after symmetry and the physical position after scanning."""
    lower, upper = np.asarray(surface.lower_bound), np.asarray(surface.upper_bound)
    for wave in planes:
        if getattr(wave, "active", True) and not (
            np.all(lower < wave.lo) and np.all(upper > wave.hi)
        ):
            raise ValueError(
                f"DGTD NTFF surface {surface.ID!r} must strictly enclose every active TF/SF box"
            )
    for obj in drives:
        if not isinstance(obj, (*_POINT_DRIVES, multi.NetworkTerminal)):
            continue
        from .terminal import terminal_bounds

        points = terminal_bounds(op, obj)
        if all(lower[d] < point[d] < upper[d] for point in points for d in axes):
            continue
        if any(
            _box_enters_through_open_face(
                np.min(points, axis=0), np.max(points, axis=0), lower, upper, face
            )
            for face in surface.omit_faces
        ):
            continue
        raise ValueError(
            f"DGTD NTFF surface {surface.ID!r} must strictly enclose "
            f"{type(obj).__name__} at {points} except through an omitted face"
        )
