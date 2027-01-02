# SPDX-License-Identifier: GPL-3.0-or-later

"""Map world positions to a zero-based Yee lattice and back, in metres."""

import numpy as np

_ZERO = np.zeros(3)
_ZERO.setflags(write=False)


def domain_origin(grid):
    """World position of global main-grid index (0, 0, 0) on every rank."""
    return getattr(grid, "domain_origin", _ZERO)


def grid_origin(grid):
    """World position of the first cell corner, including HSG boundary padding.

    MPI output coordinates refer to the assembled global array. Translate
    rank-local indices to global indices before using this function.
    """
    if getattr(grid, "is_subgrid", False) is True:
        return np.asarray(grid.local_to_global(_ZERO))
    return domain_origin(grid)


def world_position(grid, index):
    """World position of one or more grid indices, including fractional offsets."""
    return grid_origin(grid) + np.asarray(index) * grid.dl
