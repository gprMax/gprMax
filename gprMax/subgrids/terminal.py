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

"""Read-only main-grid H lookahead for the last refined half-step."""

import numpy as np


def _dipole_on_tap(source, precursors):
    """Does a magnetic current correct any H value used in the lookahead?"""
    # Use the actual normal taps and tangential slice bounds shared by CPU
    # and CUDA. A point dipole only changes one H component at one index.
    for name, _, *taps, _field in precursors.magnetic_slices:
        if not name.startswith("h" + source.polarisation):
            continue
        for tap in taps:
            if all(
                index.start <= x < index.stop if isinstance(index, slice) else x == index
                for x, index in zip(source.coord, tap)
            ):
                # An additive zero drive does nothing. Do not infer inactivity
                # from just sample N: it can be zero from window truncation.
                return np.any(source.waveformvalues_wholedt)
    return False


def bulk_stencil(precursors):
    """Can the ordinary Yee curl alone predict the incoming H samples?

    Check once per solve, not per step. Include both normal taps and, if
    enabled, the extra tap on either side of the three-point filter.
    """
    grid = precursors.G
    halo = precursors.magnetic_halo
    lo = np.array([precursors.i0, precursors.j0, precursors.k0]) - halo
    hi = np.array([precursors.i1, precursors.j1, precursors.k1]) + halo
    pml = grid.pmls["thickness"]
    for axis, start, stop, size in zip("xyz", lo, hi, (grid.nx, grid.ny, grid.nz)):
        if start < pml[axis + "0"] or stop > size - pml[axis + "max"]:
            return False

    def intersects(lower, upper):
        return np.all(lo <= upper) and np.all(hi >= lower)

    for slab in grid.pmls["internal_specs"]:
        if intersects((slab.xs, slab.ys, slab.zs), (slab.xf, slab.yf, slab.zf)):
            return False
    for source in grid.magneticdipoles:
        if source.stop >= grid.timewindow and _dipole_on_tap(source, precursors):
            return False
    for source in grid.magneticfrillsources:
        position = np.asarray(source.coord)
        if intersects(position - 1, position + 1):
            return False
    for port in grid.eigenmodeportdefs.values():
        lo_port = np.floor(np.asarray(port.p1) / grid.dl) - 1
        hi_port = np.ceil(np.asarray(port.p2) / grid.dl) + 1
        if intersects(lo_port, hi_port):
            return False
    for wave in grid.discreteplanewaves:
        lower, upper = np.asarray(wave.corners).reshape(2, 3)
        if intersects(lower, upper) and not (np.all(lower < lo) and np.all(upper > hi)):
            return False
    return True


def _difference(field, tap, axis):
    forward = list(tap)
    index = tap[axis]
    if isinstance(index, slice):
        forward[axis] = slice(index.start + 1, index.stop + 1, index.step)
    else:
        forward[axis] = index + 1
    return field[tuple(forward)] - field[tap]


class PredictedH:
    """Slice compatible with get_transverse_h; never materialise a volume."""

    def __init__(self, grid, component):
        self.grid = grid
        self.axis = "xyz".index(component)

    def __getitem__(self, tap):
        # Cyclic (i,j,k): H_i <- A H_i - B_j d_j E_k + B_k d_k E_j.
        grid = self.grid
        i = self.axis
        j, k = (i + 1) % 3, (i + 2) % 3
        electric = (grid.Ex, grid.Ey, grid.Ez)
        magnetic = (grid.Hx, grid.Hy, grid.Hz)
        ids = grid.ID[3 + i][tap]
        coeffs = grid.updatecoeffsH
        return (
            coeffs[ids, 0] * magnetic[i][tap]
            - coeffs[ids, j + 1] * _difference(electric[k], tap, j)
            + coeffs[ids, k + 1] * _difference(electric[j], tap, k)
        )
