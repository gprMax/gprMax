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

import logging
from contextlib import nullcontext

from tqdm import tqdm

import gprMax.config as config
from gprMax.model import Model
from gprMax.sources import initialise_hard_source_fields

from .convergence import convergence_progress
from .grid.cuda_grid import CUDAGrid
from .grid.fdtd_grid import FDTDGrid
from .grid.metal_grid import MetalGrid
from .grid.opencl_grid import OpenCLGrid
from .subgrids.updates import create_updates as create_subgrid_updates
from .updates.cpu_updates import CPUUpdates
from .updates.cuda_updates import CUDAUpdates
from .updates.metal_updates import MetalUpdates
from .updates.opencl_updates import OpenCLUpdates
from .updates.updates import Updates

logger = logging.getLogger(__name__)


class Solver:
    """Generic solver for Update objects"""

    dgtd = None

    def __init__(self, updates: Updates, dgtd=None):
        """
        Args:
            updates: Updates contains methods to run FDTD algorithm.
        """

        if not isinstance(updates, Updates):
            raise TypeError(
                f"updates must implement the Updates interface, got {type(updates).__name__}"
            )

        self.updates = updates
        if dgtd is not None:
            self.dgtd = dgtd
        self.solvetime = 0
        self.memused = 0

    def solve(self, iterator):
        """Time step the FDTD model.

        Args:
            iterator: can be range() or tqdm()
        """

        try:
            monitor = getattr(self, "convergence", None)
            if monitor is None:
                self._solve(iterator)
            else:
                # Count the step that triggers convergence before the bar closes.
                context = iterator if isinstance(iterator, tqdm) else nullcontext()
                with context as bar, convergence_progress(monitor, bar, "FDTD") as advance:
                    self._solve(bar.iterable if bar is not None else iterator, progress=advance)
                if monitor.converged:
                    count = self.updates.grid.completed_iterations
                    logger.info(
                        "FDTD converged after %d/%d steps at t=%g s",
                        count, self.updates.grid.iterations, count * monitor.dt,
                    )
        except BaseException:
            try:
                self._cleanup()
            except Exception:
                logger.exception("Resource cleanup failed after a solver error")
            raise
        else:
            self._cleanup()

    def _cleanup(self):
        # Release resident DG buffers and graphs while the Yee CUDA context is current.
        if self.dgtd is not None:
            del self.dgtd
        self.updates.cleanup()

    def _solve(self, iterator, *, progress=None):
        """Run and finalise only successful simulations; solve owns cleanup."""
        monitor = getattr(self, "convergence", None)
        self.updates.time_start()

        for iteration in iterator:
            # time loop at this point is at n
            self.updates.store_outputs(iteration)
            self.updates.store_snapshots(iteration)
            self.updates.observe_ntff_electric(iteration)
            self.updates.observe_sar_electric(iteration)

            # time loop at this point is working at fields updated to be at n+1/2
            self.updates.update_magnetic()
            self.updates.update_magnetic_pml()
            self.updates.update_magnetic_sources(iteration)
            self.updates.update_eigenmode_sources_magnetic(iteration)
            self.updates.update_plane_waves_magnetic(iteration)
            if self.dgtd is not None:
                self.dgtd.magnetic()

            if getattr(self.updates, "is_distributed", False) is True:
                self.updates.halo_swap_magnetic()

            # TLs read H rather than write it. Every backend samples the same
            # completed half-step, with current halos available on MPI ranks.
            self.updates.update_magnetic_edge_devices(iteration)
            # Modal H projections also require the completed magnetic halos.
            self.updates.observe_eigenmode_ports(iteration)

            if hasattr(self.updates, "hsg_2"):
                self.updates.hsg_2()

            self.updates.observe_ntff_magnetic(iteration)

            # time loop at this point is still at working on fields updated to be at n+1
            self.updates.update_electric_a()
            if self.dgtd is not None:
                self.dgtd.electric()
            # Apply the PMC ghost-image correction on the active local
            # backend. MPI ranks dispatch only their owned global faces.
            self.updates.update_symmetry_boundaries_electric()

            self.updates.update_electric_pml()
            self.updates.update_electric_sources(iteration)
            self.updates.update_eigenmode_sources_electric(iteration)
            self.updates.update_plane_waves_electric(iteration)

            # TODO: Increment iteration here if add Model to Solver
            if hasattr(self.updates, "hsg_1"):
                self.updates.hsg_1()

            # Complete the dispersive PMC correction after PML and sources,
            # mirroring the bulk dispersive update's A/B split.
            self.updates.update_symmetry_boundaries_electric_b()

            self.updates.update_electric_b()
            self.updates.update_impedance_surfaces()
            self.updates.update_network_terminals(iteration)

            if getattr(self.updates, "is_distributed", False) is True:
                self.updates.halo_swap_electric()
            if monitor is not None:
                count = iteration + 1
                if progress is not None:
                    progress()
                if count % monitor.stride == 0 or count == self.updates.grid.iterations:
                    if not isinstance(self.updates, CPUUpdates) or getattr(self.updates, "hybrid", None):
                        from .convergence_device import sync_for_check

                        sync_for_check(self.updates, monitor.start, count)
                    if monitor.check(count):
                        self.updates.grid.completed_iterations = count
                        break

        if isinstance(self.updates, CUDAUpdates):
            self.memused = self.updates.calculate_memory_used()
        if self.dgtd is not None:
            self.dgtd.validate_final_fields()
        self.updates.finalise()
        self.solvetime = self.updates.calculate_solve_time()


def create_solver(model: Model) -> Solver:
    """Create configured solver object.

    N.B. A large range of different functions exist to advance the time
    step for dispersive materials. The correct function is set by the
    set_dispersive_updates method, based on the required numerical
    precision and dispersive material type.This is done for solvers
    running on CPU, i.e. where Cython is used. CUDA and OpenCL
    dispersive material functions are handled through templating and
    substitution at runtime.

    Args:
        model: model containing the main grid and subgrids.

    Returns:
        solver: Solver object.
    """
    grid = model.G
    if config.sim_config.general.get("metal_fp64"):
        grid.metal64.bind_wall(grid)
    if isinstance(grid, FDTDGrid) and getattr(grid.impedance_surfaces, "split", None) is not None:
        from .impedance_outputs import prepare_split_outputs

        # Receiver stepping can change which traces are requested, even
        # on a geometry-fixed scan. Bind before constructing the monitor.
        grid.split_outputs = prepare_split_outputs(grid)
        grid.account_split_output_memory(grid.split_outputs)
    settings = getattr(grid, "convergence_settings", None)
    if settings is not None and isinstance(grid, FDTDGrid):
        from .fdtd_convergence import FDTDConvergenceMonitor

        # Rebuild for every case, including geometry_fixed scans with new drives.
        grid.completed_iterations = grid.iterations
        grid.convergence = FDTDConvergenceMonitor(
            settings, grid, config.get_model_config().mode, grid.iterations
        )
    if getattr(model, "subgrids", ()) and not config.sim_config.general["subgrid"]:
        raise ValueError("Model contains subgrids; run with subgrid=True (CPU only).")
    # Model.build() has reset fields and applied source stepping/Study state.
    # Do this once per run, before backend constructors upload the host fields
    # or create the subgrid coupling state. Never advance additive sources here.
    for source_grid in (grid, *getattr(model, "subgrids", ())):
        prescribed = initialise_hard_source_fields(source_grid)
        if getattr(source_grid, "is_distributed", False) is True:
            from mpi4py import MPI

            # Ranks without a local hard source still need their neighbours'
            # E(0) before the first H update. Every rank participates in the
            # decision and, if needed, the exchange; drain sends as well.
            if source_grid.comm.allreduce(prescribed, op=MPI.LOR):
                source_grid.halo_swap_electric()
                source_grid.complete_halo_swaps()

    if getattr(grid, "is_distributed", False) is True and getattr(model, "subgrids", ()):
        # Defence in depth: SubGridBase.setup normally rejects this earlier.
        raise ValueError("Subgrids cannot be coupled to an MPI domain-decomposed grid.")

    if config.sim_config.general["subgrid"] and getattr(grid, "is_distributed", False) is not True:
        updates = create_subgrid_updates(model)
        # CPU only: the CUDA path picks its dispersive kernels at build
        # time, and this would replace them with Cython function pointers.
        if config.sim_config.general["solver"] == "cpu":
            if updates.grid.maxpoles != 0:
                updates.set_dispersive_updates()
            for u in updates.updaters:
                if u.grid.maxpoles != 0:
                    u.set_dispersive_updates()
    elif type(grid) is FDTDGrid:
        updates = CPUUpdates(grid)
        if grid.maxpoles != 0:
            updates.set_dispersive_updates()
    elif getattr(grid, "is_distributed", False) is True:
        from gprMax.updates.mpi_updates import MPIUpdates

        updates = MPIUpdates(grid)
        if grid.maxpoles != 0:
            updates.set_dispersive_updates()
    elif type(grid) is CUDAGrid:
        updates = CUDAUpdates(grid)
    elif type(grid) is OpenCLGrid:
        updates = OpenCLUpdates(grid)
    elif type(grid) is MetalGrid:
        updates = MetalUpdates(grid)
    else:
        message = "Cannot create Solver: Unknown grid type"
        logger.error(message)
        raise ValueError(message)

    if getattr(grid, "dgtd_geometry", None) is not None:
        from .dgtd.backends import CUDA, OpenMP
        from .dgtd.runtime import DGTDRuntime

        from .dgtd.patches import PatchRuntimes

        def build_region():
            if grid.dgtd.mode is not None:
                from .dgtd.subgrid2d import DGTDRuntime2D

                return DGTDRuntime2D(grid, updates)
            if isinstance(updates, MetalUpdates):
                from .dgtd.metal import MetalRuntime

                return MetalRuntime(updates)
            if config.sim_config.general.get("metal_fp64"):
                from .dgtd.metal_coupled64 import CoupledMetal

                return DGTDRuntime(grid, CoupledMetal.for_grid(grid))
            backend = (
                CUDA(updates)
                if isinstance(updates, CUDAUpdates)
                else OpenMP(config.get_model_config().ompthreads)
            )
            return DGTDRuntime(grid, backend)

        try:
            runtime = PatchRuntimes(grid, build_region) if getattr(grid, "dgtd_extra", ()) else build_region()
            return Solver(updates, runtime)
        except BaseException:
            updates.cleanup()
            raise
    solver = Solver(updates)
    if settings is not None and isinstance(grid, FDTDGrid):
        solver.convergence = grid.convergence
    return solver
