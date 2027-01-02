"""Switched Huygens subgridding (Hartley et al., IEEE TAP 2022).

In HSG the inner surface drives the fine grid; in SHSG the outer one
does. The two equivalent-current corrections retain their signs and Yee
staggering. Only their sampling and injection boxes change.
"""

import logging
from contextlib import contextmanager

import numpy as np

from .grid import SubGridBaseGrid
from .subgrid_hsg import HuygensSurfaceUpdates

logger = logging.getLogger(__name__)


class _Surface(HuygensSurfaceUpdates):
    """One physical surface, with its own origin in both index spaces.

    The legacy return kernels expand the supplied bounds by is_os_sep.
    Here the bounds already describe the required box: do not expand again.
    """

    is_os_sep = 0

    def __init__(self, grid, expansion):
        self.ratio = grid.ratio
        self.interpolation = grid.interpolation
        self.i0, self.j0, self.k0 = grid.lower - expansion
        self.i1, self.j1, self.k1 = grid.upper + expansion
        self.nwx, self.nwy, self.nwz = (grid.upper - grid.lower + 2 * expansion) * grid.ratio
        self.n_boundary_cells = grid.n_boundary_cells - expansion * grid.ratio

    @contextmanager
    def bind(self, grid):
        # geometry_fixed allocates new fields on reuse. Only alias arrays
        # belonging to this solve, including its auxiliary coefficient rows.
        self.ID, self.IDlookup = grid.ID, grid.IDlookup
        self.updatecoeffsE, self.updatecoeffsH = grid.updatecoeffsE, grid.updatecoeffsH
        self.Ex, self.Ey, self.Ez = grid.Ex, grid.Ey, grid.Ez
        self.Hx, self.Hy, self.Hz = grid.Hx, grid.Hy, grid.Hz
        try:
            yield
        finally:
            # Release old arrays before reset_fields allocates replacements.
            del self.ID, self.IDlookup, self.updatecoeffsE, self.updatecoeffsH
            del self.Ex, self.Ey, self.Ez, self.Hx, self.Hy, self.Hz


class SubGridSHSG(SubGridBaseGrid):
    """The public corners still describe the inner box, in main-grid cells."""

    def __init__(self, *, main_loss, fine_loss, **kwargs):
        super().__init__(**kwargs)
        self.main_loss = main_loss
        self.fine_loss = fine_loss
        self.coupling_mode = "equal_resolution_shsg" if self.equal_resolution else "refining_shsg"

    def check_placement(self, model):
        """Resolve both boxes and check their precursor stencils before allocation."""
        self.lower = np.array([self.i0, self.j0, self.k0])
        self.upper = np.array([self.i1, self.j1, self.k1])
        if np.any(self.upper <= self.lower):
            raise ValueError(f"SHSG {self.name}: the inner surface must enclose a volume.")
        self.inner = _Surface(self, 0)
        self.outer = _Surface(self, self.is_os_sep)
        # Filtering H at the two neighbouring Yee half steps uses indices
        # [i-2, i+1]. Keep that stencil out of the domain PML.
        self.precursor_halo = 2 if self.filter else 1
        reach = self.is_os_sep + self.precursor_halo
        self.sample_lower = self.lower - reach
        self.sample_upper = self.upper + reach
        pml = model.G.pmls["thickness"]
        size = (model.G.nx, model.G.ny, model.G.nz)
        for axis, lo, hi, n in zip("xyz", self.sample_lower, self.sample_upper, size):
            if lo < pml[axis + "0"] or hi > n - pml[axis + "max"]:
                raise ValueError(
                    f"SHSG {self.name}: leave at least {self.precursor_halo} main cells between the "
                    f"outer surface and the {axis} domain boundary or PML."
                )
        for other in model.subgrids:
            if other is self:
                continue
            if np.all(self.sample_lower <= other.sample_upper) and np.all(self.sample_upper >= other.sample_lower):
                raise ValueError(f"SHSG {self.name} and {other.name}: overlapping coupling regions.")

    def validate(self, main):
        """Check final Yee materials and stepped source/receiver positions."""
        from .shsg_loss import check_overlap

        for grid in (main, self):
            for sources in (
                grid.voltagesources,
                grid.hertziandipoles,
                grid.magneticdipoles,
                grid.transmissionlines,
                grid.magneticfrillsources,
                grid.networkterminals,
            ):
                self._check_positions(grid, sources, source=True)
            self._check_positions(grid, grid.rxs, source=False)

        # Fine internal slabs and modal planes are already confined to the
        # working region by their builders. Keep their main-grid counterparts
        # clear of the switched transfer stencil as well.
        for slab in main.pmls["internal_specs"]:
            self._check_clearance("PML slab", (slab.xs, slab.ys, slab.zs), (slab.xf, slab.yf, slab.zf))
        for port in main.eigenmodeportdefs.values():
            axis = port.normal_axis
            lo = np.asarray(port.p1) / main.dl
            hi = np.asarray(port.p2) / main.dl
            lo[axis] -= 1
            self._check_clearance("eigenmode plane", np.floor(lo), np.ceil(hi))
        check_overlap(main, self)

    def _check_clearance(self, description, lower, upper):
        if np.all(self.sample_lower <= upper) and np.all(self.sample_upper >= lower):
            raise ValueError(f"SHSG {self.name}: main-grid {description} intersects the coupling region.")

    def _check_positions(self, grid, objects, *, source):
        # Receivers may also sample the overlap; neither grid may drive it.
        if grid is self:
            lower = self.n_boundary_cells if source else 1
            upper = np.array([self.nx, self.ny, self.nz]) - lower
        else:
            margin = self.is_os_sep if source else 0
            lower, upper = self.lower - margin, self.upper + margin
        for obj in objects:
            if grid is self:
                invalid = np.any(obj.coord <= lower) or np.any(obj.coord >= upper)
            else:
                invalid = np.all(obj.coord >= lower) and np.all(obj.coord <= upper)
            if invalid:
                raise ValueError(
                    f"SHSG {self.name}: {type(obj).__name__} at {obj.coord} is outside "
                    "its working region. Use the fine grid inside the inner surface, "
                    "the main grid outside the outer surface, and only receivers in the overlap."
                )

    # The updater names refer to HSG roles, not physical SHSG locations.
    def update_magnetic_is(self, precursors):
        self.outer.update_magnetic_is(precursors)

    def update_electric_is(self, precursors):
        self.outer.update_electric_is(precursors)

    def update_magnetic_os(self, main_grid):
        self.inner.update_magnetic_os(main_grid)

    def update_electric_os(self, main_grid):
        self.inner.update_electric_os(main_grid)

    def print_info(self):
        logger.info(
            f"[{self.name}] SHSG 1:{self.ratio}, "
            f"{self.nx} x {self.ny} x {self.nz} cells; one outer guard cell, no auxiliary PML. "
            f"Numerical losses (E, H): main={self.main_loss}, fine={self.fine_loss}."
        )
