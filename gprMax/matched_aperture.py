"""One-sided material stencil for a matched Yee aperture."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np

from gprMax import config
from gprMax.cython.yee_cell_build import (
    build_electric_components,
    build_magnetic_components,
)
from gprMax.cython.yee_cell_setget_rigid import RIGID_VOLUME
from gprMax.yee_ownership import electric_edge_slot


def _restore_rigid_faces(grid, slab, cells, normal, face, *, electric, magnetic):
    """Recover fixed volume IDs overwritten by a later box behind the cut.

    The Yee builders deliberately skip rigid edges. A rigid volume stamps
    both faces when drawn, so its last writer may be on the detached side.
    Keep an existing device claim (including draw order at transverse
    interfaces) and leave separately drawn thin edges and plates alone.
    """
    rear = list(cells)
    rear[normal] = cells[normal].start + (1 if face else -1)
    if not 0 <= rear[normal] < grid.size[normal]:
        return
    front = list(cells)
    front[normal] = cells[normal].start
    front, rear = tuple(front), tuple(rear)
    fixed = np.all(grid.rigidE[(slice(None), *front)] & RIGID_VOLUME, axis=0)
    backing = np.all(grid.rigidE[(slice(None), *rear)] & RIGID_VOLUME, axis=0)
    if not fixed.any() or not backing.any():
        return

    # Cell solids may reference an anisotropic triplet. Edges and faces
    # must always carry the corresponding scalar component.
    ids = np.asarray(
        [
            [d.numID for d in m.directional_materials] if m.directional_materials else [m.numID] * 3
            for m in grid.materials
        ],
        dtype=grid.ID.dtype,
    )
    pec = np.array([m.is_pec for m in grid.materials])
    shape = grid.solid[front].shape
    axes = [a for a in range(3) if a != normal]
    if electric:
        for index, axis in enumerate(axes):
            # Each tangential edge has two possible owners in the slice.
            faces = np.moveaxis(slab.ID[axis], normal, 0)
            view = faces[face]
            device_ids = ids[grid.solid[front], axis]
            rear_ids = ids[grid.solid[rear], axis]
            overwritten = np.zeros_like(view, dtype=bool)
            retained = np.zeros_like(view, dtype=bool)
            owners = []
            for offset in (0, 1):
                area = [slice(0, n) for n in shape]
                area[1 - index] = slice(offset, shape[1 - index] + offset)
                area = tuple(area)
                # An explicit edge/plate claims every incident cell, even
                # when its ID matches the backing. Only a later direct
                # volume write restores a volume-only claim on that edge.
                slot = electric_edge_slot(axis, normal, face, offset)
                volume = fixed & (grid.rigidE[(slot, *front)] == RIGID_VOLUME)
                owners.append((area, volume))
                overwritten[area] |= backing & (view[area] == rear_ids)
                retained[area] |= fixed & (view[area] == device_ids)
            # If both claims were erased, the opposite edge of this same
            # cell can recover draw order. Accept only a device-owned ID.
            replace = overwritten & ~retained
            for area, volume in owners:
                use = replace[area] & volume
                view[area][use] = device_ids[use]
                opposite = faces[1 - face][area]
                replace[area] &= ~(volume & ((device_ids == opposite) | pec[device_ids]))
    if magnetic:
        view = np.moveaxis(slab.ID[normal + 3], normal, 0)[face]
        view = view[: shape[0], : shape[1]]
        use = (grid.rigidH[(normal * 2 + face, *front)] != 0) & backing
        use &= view == ids[grid.solid[rear], normal]
        view[use] = ids[grid.solid[front], normal][use]


def _surface_ids(grid, port, *, electric, magnetic):
    """Rebuild the cut as the end face of a one-cell device slice.

    The ordinary Yee builders clamp a missing neighbour at a grid wall.
    Here that clamp continues the device material into the guide. Transverse
    averaging, directional assignments and PEC constraints still use the
    physical geometry. Only tangential E and normal H live on the cut.
    """
    normal = port.normal_axis
    plane = port.plane_index
    device = plane if port.direction == "+" else plane - 1
    # A rank can own only part of a port or lie wholly outside it. Its
    # ordinary negative halo supplies the adjacent cell for a minus port.
    if not 0 <= device < grid.size[normal]:
        return
    lower = np.zeros(3, dtype=int)
    upper = np.array(grid.size, dtype=int)
    lower[normal], upper[normal] = device, device + 1
    for axis, start, stop in zip(port.transverse_axes, port.transverse_start, port.transverse_stop):
        lower[axis] = max(0, start - 1)
        upper[axis] = min(grid.size[axis], stop + 1)
    if np.any(upper <= lower):
        return
    cells = tuple(slice(a, b) for a, b in zip(lower, upper))
    nodes = tuple(slice(a, b + 1) for a, b in zip(lower, upper))
    # The local material catalogue is shared, including any new compounds.
    # Build on a private ID array. Leave solids, tags and remote fields intact.
    dimensions = upper - lower
    slab = SimpleNamespace(
        nx=dimensions[0],
        ny=dimensions[1],
        nz=dimensions[2],
        IDlookup=grid.IDlookup,
        materials=grid.materials,
        ID=grid.ID[(slice(None), *nodes)].copy(order="C"),
    )
    solid = np.ascontiguousarray(grid.solid[cells])
    if electric:
        rigid = np.ascontiguousarray(grid.rigidE[(slice(None), *cells)])
        build_electric_components(solid, rigid, slab.ID, slab)
    if magnetic:
        rigid = np.ascontiguousarray(grid.rigidH[(slice(None), *cells)])
        harmonic = config.get_model_config().magnetic_averaging_mode == "harmonic"
        build_magnetic_components(solid, rigid, slab.ID, slab, harmonic)
    _restore_rigid_faces(grid, slab, cells, normal, plane - device, electric=electric, magnetic=magnetic)

    def transfer(component):
        src = [plane - device] * 3
        dst = [plane] * 3
        for axis, start, stop in zip(port.transverse_axes, port.transverse_start, port.transverse_stop):
            # A tangential electric edge along the rim has a separate wall
            # condition. Do not change that edge or the adjacent exterior.
            interior = component < 3 and component != axis
            a, b = max(start + interior, lower[axis]), min(stop, upper[axis])
            if b <= a:
                return
            src[axis] = slice(a - lower[axis], b - lower[axis])
            dst[axis] = slice(a, b)
        grid.ID[(component, *dst)] = slab.ID[(component, *src)]

    if electric:
        for axis in port.transverse_axes:
            transfer(axis)
    if magnetic:
        transfer(normal + 3)


def _window_bounds(port):
    """Snapped global intervals with a single plane on the normal axis."""
    bounds = [(port.global_plane_index, port.global_plane_index)] * 3
    for axis, start, stop in zip(
        port.transverse_axes, port.global_transverse_start, port.global_transverse_stop
    ):
        bounds[axis] = (start, stop)
    return bounds


def _claims_window(port, bounds, window):
    """Does this guide write or clear any of the other window's interior?"""
    for axis in port.transverse_axes:
        if window[axis][1] <= bounds[axis][0] or bounds[axis][1] <= window[axis][0]:
            return False  # Only touching the PEC rim is allowed.
    start, stop = window[port.normal_axis]
    plane = port.global_plane_index
    if start == stop == plane:
        return True
    # Coupling also zeros fields behind an internal cut, out to the wall.
    return start < plane if port.direction == "+" else stop > plane


def validate_guide_windows(grid):
    """A single physical guide must own each aperture, across all modes."""
    windows = []
    for port in (*grid.eigenmodesources, *grid.eigenmodereceivers):
        spec = grid.virtual_waveguide_specs.get(port.port_index)
        if spec is None:
            continue
        if spec.matched:
            validate_matched_plane(grid, port)
        windows.append((port, _window_bounds(port)))
    for (first, a), (second, b) in combinations(windows, 2):
        if _claims_window(first, a, b) or _claims_window(second, b, a):
            raise ValueError(
                f"Matched ports {first.port_index} and {second.port_index} overlap on the Yee grid "
                "or enter another guide's detached region. Use one port for multiple modes "
                "on the same aperture."
            )


def _device_pml(grid, port):
    """Find PML cells in the first retained layer, allowing a flush rear PML."""
    axis = port.normal_axis
    plane = port.global_plane_index
    device = plane if port.direction == "+" else plane - 1
    bounds = _window_bounds(port)
    bounds[axis] = (device, device + 1)
    thickness = grid.pmls["thickness"]
    for name, length, (start, stop) in zip("xyz", getattr(grid, "global_size", grid.size), bounds):
        if start < thickness[name + "0"]:
            return name + "0"
        if stop > length - thickness[name + "max"]:
            return name + "max"
    for spec in grid.pmls["internal_specs"]:
        slab = ((spec.xs, spec.xf), (spec.ys, spec.yf), (spec.zs, spec.zf))
        if all(a < d and c < b for (a, b), (c, d) in zip(bounds, slab)):
            return spec.ID
    return None


def validate_matched_plane(grid, port):
    """Validate the device layer and return whether this is an exterior cut."""
    axis = port.normal_axis
    plane = port.global_plane_index
    end = getattr(grid, "global_size", grid.size)[axis]
    exterior = not 0 < plane < end
    if exterior and (plane, port.direction) not in ((0, "+"), (end, "-")):
        raise ValueError("An exterior matched port must point into the device (+ at 0, - at max).")
    face = "xyz"[axis] + ("max" if plane else "0")
    conflict = exterior and (bool(grid.pmls["thickness"][face]) or face in grid.symmetry_boundaries)
    pml = _device_pml(grid, port)
    if hasattr(grid, "global_size"):
        # Only ranks adjacent to the wall may have this PML. Fail together
        # before any of the modal material collectives start.
        checks = grid.comm.allgather((conflict, pml))
        conflict = any(wall for wall, _ in checks)
        pml = next((name for _, name in checks if name is not None), None)
    if conflict:
        raise ValueError(
            f"Exterior matched port on {face} requires zero PML thickness and no symmetry "
            "condition on that face. The matched guide supplies its own termination."
        )
    if pml is not None:
        raise ValueError(
            f"Matched port {port.port_index} overlaps PML '{pml}' on its device side. "
            "Keep the first device-side cell layer of the aperture outside the PML."
        )
    if exterior and hasattr(grid, "parent_grid"):
        raise ValueError("An exterior matched port requires a main grid.")
    return exterior


def prepare_matched_apertures(grid, *, electric=True, magnetic=True):
    """Use the device face for the modal solve, main update and auxiliary guide."""
    for port in (*grid.eigenmodesources, *grid.eigenmodereceivers):
        spec = grid.virtual_waveguide_specs.get(port.port_index)
        if spec is None or not spec.matched:
            continue
        # Outer walls already use the clamped physical Yee stencil.
        if 0 < port.global_plane_index < getattr(grid, "global_size", grid.size)[port.normal_axis]:
            _surface_ids(grid, port, electric=electric, magnetic=magnetic)
        if magnetic:
            grid._matched_apertures.add(port.port_index)
