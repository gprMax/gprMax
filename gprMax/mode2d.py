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

"""Shared geometry of the reduced 2-D Yee modes.

The reduced solvers retain the three-dimensional Yee arrays.  A TM model is
one cell thick on its invariant axis and its live field layer is index zero.
A TE model needs two cells so that the tangential electric fields and the
normal magnetic field share the interior plane at index one.  The extra TE
cell is storage topology, not a second physical 2-D sampling plane.
"""

from __future__ import annotations

from dataclasses import dataclass

AXES = "xyz"
ELECTRIC_COMPONENTS = ("Ex", "Ey", "Ez")
MAGNETIC_COMPONENTS = ("Hx", "Hy", "Hz")


@dataclass(frozen=True)
class Mode2DGeometry:
    """Live-plane and field-component description of one reduced mode."""

    mode: str
    polarisation: str
    invariant_axis: int
    live_index: int
    active_electric: tuple[str, ...]
    active_magnetic: tuple[str, ...]

    @property
    def invariant_axis_name(self) -> str:
        return AXES[self.invariant_axis]

    @property
    def collocation_strides(self) -> tuple[int, int, int]:
        """Yee-neighbour strides used to collocate fields at the live plane."""

        strides = [1, 1, 1]
        if self.polarisation == "TE":
            strides[self.invariant_axis] = 0
        return tuple(strides)


def mode2d_geometry(mode: str) -> Mode2DGeometry | None:
    """Return reduced-mode geometry, or ``None`` for a three-dimensional mode."""

    if not mode.startswith("2D"):
        return None
    parts = mode.split()
    if len(parts) != 2 or len(parts[1]) != 3:
        raise ValueError(f"invalid 2-D model mode {mode!r}")
    family = parts[1][:2]
    axis_name = parts[1][2].lower()
    if family not in ("TM", "TE") or axis_name not in AXES:
        raise ValueError(f"invalid 2-D model mode {mode!r}")
    invariant_axis = AXES.index(axis_name)
    if family == "TM":
        active_electric = (ELECTRIC_COMPONENTS[invariant_axis],)
        active_magnetic = tuple(
            component
            for axis, component in enumerate(MAGNETIC_COMPONENTS)
            if axis != invariant_axis
        )
        live_index = 0
    else:
        active_electric = tuple(
            component
            for axis, component in enumerate(ELECTRIC_COMPONENTS)
            if axis != invariant_axis
        )
        active_magnetic = (MAGNETIC_COMPONENTS[invariant_axis],)
        live_index = 1
    return Mode2DGeometry(
        mode=mode,
        polarisation=family,
        invariant_axis=invariant_axis,
        live_index=live_index,
        active_electric=active_electric,
        active_magnetic=active_magnetic,
    )


def mode2d_code(mode: str) -> int:
    """Return the kernel mode encoding for ``mode``.

    Encoding: -1 = 3D, 0/1/2 = 2D TM invariant x/y/z, 3/4/5 = 2D TE
    invariant x/y/z.
    """
    geometry = mode2d_geometry(mode)
    if geometry is None:
        return -1
    if geometry.polarisation == "TM":
        return geometry.invariant_axis
    return 3 + geometry.invariant_axis
