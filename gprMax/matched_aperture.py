"""One-sided material stencil for a matched Yee aperture."""

from types import SimpleNamespace

import numpy as np

from gprMax import config
from gprMax.cython.yee_cell_build import (
    build_electric_components,
    build_magnetic_components,
)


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
    fixed = np.all(grid.rigidE[(slice(None), *front)], axis=0)
    backing = np.all(grid.rigidE[(slice(None), *rear)], axis=0)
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
                owners.append(area)
                overwritten[area] |= backing & (view[area] == rear_ids)
                retained[area] |= fixed & (view[area] == device_ids)
            # If both claims were erased, the opposite edge of this same
            # cell can recover draw order. Accept only a device-owned ID.
            replace = overwritten & ~retained
            for area in owners:
                use = replace[area] & fixed
                view[area][use] = device_ids[use]
                opposite = faces[1 - face][area]
                replace[area] &= ~(fixed & ((device_ids == opposite) | pec[device_ids]))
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


def validate_matched_plane(grid, port):
    """Return whether a matched plane is on a supported exterior face."""
    axis = port.normal_axis
    plane = port.global_plane_index if hasattr(grid, "global_size") else port.plane_index
    end = getattr(grid, "global_size", grid.size)[axis]
    if 0 < plane < end:
        return False
    if (plane, port.direction) not in ((0, "+"), (end, "-")):
        raise ValueError("An exterior matched port must point into the device (+ at 0, - at max).")
    face = "xyz"[axis] + ("max" if plane else "0")
    conflict = bool(grid.pmls["thickness"][face]) or face in grid.symmetry_boundaries
    if hasattr(grid, "global_size"):
        # Only ranks adjacent to the wall may have this PML. Fail together
        # before any of the modal material collectives start.
        conflict = any(grid.comm.allgather(conflict))
    if conflict:
        raise ValueError(
            f"Exterior matched port on {face} requires zero PML thickness and no symmetry "
            "condition on that face. The matched guide supplies its own termination."
        )
    if hasattr(grid, "parent_grid"):
        raise ValueError("An exterior matched port requires a main grid.")
    return True


def prepare_matched_apertures(grid, *, electric=True, magnetic=True):
    """Use the device face for the modal solve, main update and auxiliary guide."""
    for port in (*grid.eigenmodesources, *grid.eigenmodereceivers):
        spec = grid.virtual_waveguide_specs.get(port.port_index)
        if spec is None or not spec.matched:
            continue
        # Outer walls already use the clamped physical Yee stencil.
        if not validate_matched_plane(grid, port):
            _surface_ids(grid, port, electric=electric, magnetic=magnetic)
        if magnetic:
            grid._matched_apertures.add(port.port_index)
