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

from __future__ import annotations

import datetime
import gc
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import humanize
import numpy as np
from colorama import Fore, Style, init

from gprMax.hash_cmds_file import parse_hash_commands
from gprMax.scene import Scene

if TYPE_CHECKING:
    from gprMax.mpi_model import MPIModel

init()

import gprMax.config as config
from gprMax.config import ModelConfig

from ._version import __version__, codename
from .model import Model
from .solvers import create_solver
from .utilities.host_info import (
    print_cuda_info,
    print_host_info,
    print_metal_info,
    print_opencl_info,
    set_omp_threads,
)
from .utilities.utilities import get_terminal_width, logo, timer

logger = logging.getLogger(__name__)


class Context:
    """Standard context for building and running models.

    Models are run one after another and each model can exploit
    parallelisation using either OpenMP (CPU), CUDA (GPU), or OpenCL
    (CPU/GPU).
    """

    def __init__(self):
        self.model_range = range(config.sim_config.model_start, config.sim_config.model_end)
        self.sim_start_time = 0
        self.sim_end_time = 0
        # Persists across _run_model() calls so geometry_fixed can reuse it
        # on model_num > 0 runs, where model_config.reuse_geometry() is True
        # and no new Model is created.
        self.model: Optional[Model] = None

    def _start_simulation(self) -> None:
        """Run pre-simulation steps

        Start simulation timer. Output copyright notice and host info.
        """
        self.sim_start_time = timer()
        self.print_logo_copyright()
        print_host_info(config.sim_config.hostinfo)
        if config.sim_config.general["solver"] == "cuda":
            print_cuda_info(config.sim_config.devices["devs"])
        elif config.sim_config.general["solver"] == "opencl":
            print_opencl_info(config.sim_config.devices["devs"])
        elif config.sim_config.general["solver"] == "metal":
            print_metal_info(config.sim_config.devices["devs"])

    def _end_simulation(self) -> None:
        """Run post-simulation steps

        Stop simulation timer. Output timing information.
        """
        self.sim_end_time = timer()
        self.print_sim_time_taken()

    def run(self) -> Dict:
        """Run the simulation in the correct context.

        Returns:
            results: dict that can contain useful results/data from simulation.
        """

        self._start_simulation()

        for i in self.model_range:
            self._run_model(i)

        results = {}
        if config.sim_config.study is not None:
            study_result = config.sim_config.study.finalise()
            if study_result is not None:
                results["study"] = study_result

        self._end_simulation()

        return results

    def _run_model(self, model_num: int) -> None:
        """Process for running a single model.

        Args:
            model_num: index of model to be run
        """

        config.sim_config.set_current_model(model_num)
        model_config = self._create_model_config(model_num)
        config.sim_config.set_model_config(model_config)

        if not model_config.reuse_geometry():
            scene = self._get_scene(model_num)
            self.model = self._create_model()
            if config.sim_config.study is not None:
                config.sim_config.study.bind_scene(scene)
            scene.create_internal_objects(self.model)
        else:
            # model_config is freshly created every call (unlike self.model,
            # which is reused as-is), so fields normally set once in
            # Model.__init__()/create_internal_objects() - which don't run on
            # this path - need to be resolved again here. This includes not
            # just ompthreads, but everything build_geometry() would
            # otherwise have derived (mode, dispersive-material settings) -
            # see ModelConfig.restore_geometry_derived_config()'s docstring.
            reference_config = config.sim_config.get_model_config(config.sim_config.model_start)
            model_config.restore_geometry_derived_config(reference_config)
            model_config.ompthreads = set_omp_threads(model_config.ompthreads)

        self.model.build()

        dry_run = bool(getattr(config.sim_config.args, "dry_run", False))
        report_json = getattr(config.sim_config.args, "report_json", None)
        if dry_run or report_json is not None:
            report = self._build_preflight_report(self.model, model_config)
            if report_json is not None:
                report_path = Path(report_json)
                if not str(report_json).strip():
                    raise ValueError("report_json path cannot be empty")
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                logger.info(f"Written pre-flight report: {report_path}")
            if dry_run:
                logger.info(
                    "Pre-flight summary: mode=%s, cells=%sx%sx%s (%s total), dt=%.6g s, "
                    "iterations=%s, solver=%s",
                    report["mode"],
                    *report["grid_cells"],
                    report["total_cells"],
                    report["dt_s"],
                    report["iterations"],
                    report["solver"],
                )

        if not config.sim_config.geometry_only and not dry_run:
            solver = create_solver(self.model)
            self.model.solve(solver)
            del solver

        if not config.sim_config.geometry_fixed:
            # Manual garbage collection required to stop memory leak on GPUs
            # when using pycuda
            del self.model.G
            self.model = None

        gc.collect()

    @staticmethod
    def _build_preflight_report(model, model_config) -> dict:
        """Build a JSON-serializable pre-flight summary from a built model."""
        grid = model.G
        nx, ny, nz = int(grid.nx), int(grid.ny), int(grid.nz)
        return {
            "title": getattr(model, "title", None),
            "mode": getattr(model_config, "mode", None),
            "solver": config.sim_config.general.get("solver"),
            "grid_cells": [nx, ny, nz],
            "total_cells": nx * ny * nz,
            "dx_dy_dz_m": [float(grid.dx), float(grid.dy), float(grid.dz)],
            "dt_s": float(grid.dt),
            "iterations": int(grid.iterations),
            "time_window_s": float(grid.timewindow),
            "nsrc": int(len(getattr(grid, "srcs", []))),
            "nrx": int(len(getattr(grid, "rxs", []))),
        }

    def _create_model_config(self, model_num: int) -> ModelConfig:
        """Create model config and save to global config."""
        return ModelConfig(model_num)

    def _get_scene(self, model_num: int) -> Scene:
        # API for multiple scenes / model runs
        scene = config.sim_config.get_scene(model_num)

        # If there is no scene, process the hash commands
        if scene is None:
            scene = Scene()
            config.sim_config.set_scene(scene, model_num)
            # Parse the input file into user objects and add them to the scene
            scene = parse_hash_commands(scene)

        return scene

    def _create_model(self) -> Model:
        return Model()

    def print_logo_copyright(self) -> None:
        """Prints gprMax logo, version, and copyright/licencing information."""
        logo_copyright = logo(f"{__version__} ({codename})")
        logger.basic(logo_copyright)

    def print_sim_time_taken(self) -> None:
        """Prints the total simulation time based on context."""
        s = (
            "=== Simulation completed in "
            f"{humanize.precisedelta(datetime.timedelta(seconds=self.sim_end_time - self.sim_start_time), format='%0.4f')}"
        )
        logger.basic(f"{s} {'=' * (get_terminal_width() - 1 - len(s))}\n")


class MPIContext(Context):
    def __init__(self):
        super().__init__()
        from gprMax.mpi_support import require_mpi

        MPI = require_mpi("MPI domain decomposition")
        world = MPI.COMM_WORLD
        self.rank = world.rank

        requested_mpi_size = int(np.prod(config.sim_config.mpi))
        if world.size < requested_mpi_size:
            raise ValueError(
                f"MPI_COMM_WORLD size of {world.size} is too small for requested dimensions of"
                f" {config.sim_config.mpi}. {requested_mpi_size} ranks are required."
            )

        active = self.rank < requested_mpi_size
        comm = world.Split(color=0 if active else MPI.UNDEFINED, key=self.rank)
        self.comm = comm if active else None

        if not active:
            logger.warning(
                f"Rank {self.rank}: Only {requested_mpi_size} MPI ranks required for the"
                " dimensions specified. Either increase your MPI dimension size, or request"
                " fewer MPI tasks."
            )

    def _create_model(self) -> MPIModel:
        from gprMax.mpi_model import MPIModel

        return MPIModel(comm=self.comm)

    def run(self) -> Dict:
        if self.comm is None:
            return {}
        try:
            result = super().run()
            # A geometry-fixed series retains the same MPIGrid (and its
            # committed halo datatypes) across every model run. Release them
            # only after the complete series has finished. Ordinary grids are
            # retired in _run_model() and self.model is already None here.
            if self.model is not None:
                self.model.G.free_halo_maps()
            logger.debug("Waiting for all ranks to finish.")
            self.comm.Barrier()
            logger.debug("Completed.")
            self._free_comm()
            return result
        except:
            logger.exception(f"Rank {self.rank} encountered an error. Aborting...")
            self.comm.Abort(1)

    def _free_comm(self) -> None:
        from mpi4py import MPI

        if self.comm is not None and self.comm not in (MPI.COMM_WORLD, MPI.COMM_NULL):
            self.comm.Free()
        self.comm = None

    def _run_model(self, model_num: int) -> None:
        """Process for running a single model.

        Args:
            model_num: index of model to be run
        """

        config.sim_config.set_current_model(model_num)
        model_config = self._create_model_config(model_num)
        config.sim_config.set_model_config(model_config)

        if not model_config.reuse_geometry():
            self.model = self._create_model()
            scene = self._get_scene(model_num)
            if config.sim_config.study is not None:
                config.sim_config.study.bind_scene(scene)
            scene.create_internal_objects(self.model)
        else:
            # model_config is freshly created every call (unlike self.model,
            # which is reused as-is), so fields normally set once in
            # Model.__init__()/create_internal_objects() - which don't run on
            # this path - need to be resolved again here. This includes not
            # just ompthreads, but everything build_geometry() would
            # otherwise have derived (mode, dispersive-material settings) -
            # see ModelConfig.restore_geometry_derived_config()'s docstring.
            reference_config = config.sim_config.get_model_config(config.sim_config.model_start)
            model_config.restore_geometry_derived_config(reference_config)
            model_config.ompthreads = set_omp_threads(model_config.ompthreads)

        self.model.build()

        dry_run = bool(getattr(config.sim_config.args, "dry_run", False))
        report_json = getattr(config.sim_config.args, "report_json", None)
        if dry_run or report_json is not None:
            report = self._build_preflight_report(self.model, model_config)
            if report_json is not None:
                report_path = Path(report_json)
                if not str(report_json).strip():
                    raise ValueError("report_json path cannot be empty")
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                logger.info(f"Written pre-flight report: {report_path}")
            if dry_run:
                logger.info(
                    "Pre-flight summary: mode=%s, cells=%sx%sx%s (%s total), dt=%.6g s, "
                    "iterations=%s, solver=%s",
                    report["mode"],
                    *report["grid_cells"],
                    report["total_cells"],
                    report["dt_s"],
                    report["iterations"],
                    report["solver"],
                )

        if not config.sim_config.geometry_only and not dry_run:
            solver = create_solver(self.model)
            self.model.solve(solver)
            del solver

        if not config.sim_config.geometry_fixed:
            # Manual garbage collection required to stop memory leak on GPUs
            # when using pycuda
            self.model.G.free_halo_maps()
            del self.model.G
            self.model = None

        gc.collect()


class TaskfarmContext(Context):
    """Mixed mode MPI/OpenMP/CUDA context - MPI task farm is used to distribute
    models, and each model parallelised using either OpenMP (CPU),
    CUDA (GPU), or OpenCL (CPU/GPU).
    """

    def __init__(self):
        super().__init__()
        from gprMax.mpi_support import require_mpi
        from gprMax.taskfarm import TaskfarmExecutor

        MPI = require_mpi("MPI task farming")
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.rank
        self.TaskfarmExecutor = TaskfarmExecutor

    @staticmethod
    def _build_preflight_report(model, model_config) -> dict:
        """Build a JSON-serializable pre-flight summary from a built model."""
        grid = model.G
        nx, ny, nz = int(grid.nx), int(grid.ny), int(grid.nz)
        return {
            "title": getattr(model, "title", None),
            "mode": getattr(model_config, "mode", None),
            "solver": config.sim_config.general.get("solver"),
            "grid_cells": [nx, ny, nz],
            "total_cells": nx * ny * nz,
            "dx_dy_dz_m": [float(grid.dx), float(grid.dy), float(grid.dz)],
            "dt_s": float(grid.dt),
            "iterations": int(grid.iterations),
            "time_window_s": float(grid.timewindow),
            "nsrc": int(len(getattr(grid, "srcs", []))),
            "nrx": int(len(getattr(grid, "rxs", []))),
        }

    def _create_model_config(self, model_num: int) -> ModelConfig:
        """Create model config and save to global config.

        Set device in model config according to MPI rank.
        """
        model_config = super()._create_model_config(model_num)
        # Set GPU deviceID according to worker rank. OpenCL's
        # detect_opencl() enumerates every visible device (across all
        # platforms) into devices["devs"], exactly like CUDA's
        # detect_cuda_gpus() - so the same per-rank indexing applies.
        # Metal is deliberately NOT handled here: detect_metal() only
        # ever calls MTLCreateSystemDefaultDevice() (gprMax/utilities/
        # host_info.py), so devices["devs"] always has exactly one entry
        # (key 0) - there is no multi-GPU enumeration to index into yet.
        # Adding self.rank - 1 indexing here would raise KeyError for
        # every worker rank beyond the first, rather than genuinely
        # fixing device assignment.
        if config.sim_config.general["solver"] in ("cuda", "opencl"):
            model_config.device = {
                "dev": config.sim_config.devices["devs"][self.rank - 1],
                "deviceID": self.rank - 1,
                "snapsgpu2cpu": False,
            }
        return model_config

    def _run_model(self, **work) -> None:
        """Process for running a single model.

        Args:
            work: dict of any additional information that is passed to MPI
                workers. By default only model number (i) is used.
        """
        return super()._run_model(work["i"])

    def run(self) -> Optional[List[Optional[Dict]]]:
        """Specialise how the models are run.

        Returns:
            results: dict that can contain useful results/data from simulation.
        """

        if self.rank == 0:
            self._start_simulation()

            s = f"\n--- Input file: {config.sim_config.input_file_path}"
            logger.basic(
                Fore.GREEN + f"{s} {'-' * (get_terminal_width() - 1 - len(s))}\n" + Style.RESET_ALL
            )

            sys.stdout.flush()

        # Contruct TaskfarmExecutor
        executor = self.TaskfarmExecutor(self._run_model, comm=self.comm)

        # Check GPU resources versus number of MPI tasks
        resource_error = None
        if (
            executor.is_master()
            and config.sim_config.general["solver"] == "cuda"
            and executor.size - 1 > len(config.sim_config.devices["devs"])
        ):
            resource_error = (
                "Not enough GPU resources for number of "
                "MPI tasks requested. Number of MPI tasks "
                "should be equal to number of GPUs + 1."
            )
        resource_error = self.comm.bcast(resource_error, root=executor.master)
        if resource_error is not None:
            raise ValueError(resource_error)

        jobs = [{"i": i} for i in self.model_range]
        # Join workers before propagating a failed batch collectively. A
        # master-only exception can be masked by zero-exit workers in Hydra.
        results = executor.run_collective(jobs)

        if executor.is_master():
            self._end_simulation()
            return results
