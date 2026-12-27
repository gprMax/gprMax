"""Identify individually drawn electric edges in the Yee rigidity flags."""

from gprMax.cython.yee_cell_setget_rigid import EXPLICIT_EDGE, RIGID_VOLUME

# Slot order in set_rigid_Ex/Ey/Ez, relative to the two cyclic transverse axes.
_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))


def electric_edge_slot(axis, normal, face, offset):
    """Return the rigidE slot for one of the two parallel edges of a cell face."""
    corner = (face, offset) if normal == (axis + 1) % 3 else (offset, face)
    return 4 * axis + _CORNERS.index(corner)


def explicit_electric_edge(grid, axis, coord):
    """Whether the final assignment came from an Edge or a thin face."""
    b, c = (axis + 1) % 3, (axis + 2) % 3
    explicit = False
    for slot, (db, dc) in enumerate(_CORNERS, start=4 * axis):
        cell = list(coord)
        cell[b] -= db
        cell[c] -= dc
        if all(0 <= i < n for i, n in zip(cell, grid.rigidE.shape[1:])):
            flags = grid.rigidE[(slot, *cell)]
            # Explicit writes mark every incident cell. A volume-only
            # claim in any one of them therefore came later and set the ID.
            if flags == RIGID_VOLUME:
                return False
            if flags & EXPLICIT_EDGE:
                explicit = True
    return explicit
