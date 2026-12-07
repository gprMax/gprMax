"""Advance a DG patch and the tangential Yee edges that close its boundary."""

import json
import logging
import math
import tempfile
from pathlib import Path

import numpy as np

import gprMax.config as config
from gprMax.impedance_surfaces import surface_impedance_model_to_geometry_metadata

from ..cuda_subgrid_updates import CUDASubgridUpdater
from ..updates import SubgridUpdater
from .backends import CUDA, OpenMP
from .coupling import YeeCoupling
from .cuda_ab import CudaABStepper
from .cuda_graph import capture
from .lts import ABSchedule, ABStepper
from .operator import DGOperator, read_mesh

logger = logging.getLogger(__name__)

# Carpenter–Kennedy five-stage, fourth-order, two-register explicit RK.
RK_A = (
    0.0,
    -567301805773 / 1357537059087,
    -2404267990393 / 2016746695238,
    -3550918686646 / 2091501179385,
    -1275806237668 / 842570457699,
)
RK_B = (
    1432997174477 / 9575080441755,
    5161836677717 / 13612068292357,
    1720146321549 / 2090206949498,
    3134564353537 / 4481467310338,
    2277821191437 / 14882151754819,
)
RK_C = (
    0.0,
    1432997174477 / 9575080441755,
    2526269341429 / 6820363962896,
    2006345519317 / 3224310063776,
    2802321613138 / 2924317926251,
)


class DGGeometry:
    """Mesh and coupling operators shared by geometry-only and time-domain runs."""

    def __init__(self, grid):
        spec = grid.dgtd
        # Subgrid material definitions are complete here, including database materials.
        self.mesh = mesh = read_mesh(
            spec, grid.dl, materials=grid.materials, export=config.sim_config.args.geometry_only
        )
        eps0 = config.sim_config.em_consts["e0"]
        self.op = op = DGOperator(
            mesh, spec, grid.materials, grid.surface_impedance_models, eps0, config.m0
        )
        self.link = link = YeeCoupling(op, grid, eps0)
        self.ab = None
        if spec.time_integrator == "rk4":
            rate = max(1 / op.dt_limit, link.decay / spec.courant)
            self.steps = max(1, math.ceil(grid.dt * 0.5 * rate))
            self.dt = grid.dt / (2 * self.steps)
        else:
            self.ab = ABSchedule(
                op,
                grid.dt / 2,
                spec.courant / link.decay if link.decay else np.inf,
                spec.time_integrator == "lts-ab3",
            )
            self.steps, self.dt = self.ab.steps, self.ab.dt
        op.prepare_walls(self.dt, RK_C)
        wall_names = set(str(s) for s in mesh["tri_names"])
        boundaries = {s: spec.boundaries.get(s, s) for s in sorted(wall_names)}
        wall_ids = {name: getattr(val, "ID", val) for name, val in boundaries.items()}
        wall_hashes = {}
        self.impedance_models = {}
        for name, val in boundaries.items():
            law = grid.surface_impedance_models.get(val) if isinstance(val, str) else val
            if law is not None:
                wall_hashes[name] = law.model_hash
                self.impedance_models[name] = surface_impedance_model_to_geometry_metadata(law)
        materials = {str(s): spec.materials.get(str(s), str(s)) for s in mesh["tet_names"]}
        table = {m.ID: (m.er, m.se, m.mr, m.sm) for m in grid.materials}
        self.volume_properties = np.array(
            [table[materials[str(name)]] for name in mesh["tet_names"]]
        )
        self.metadata = {
            "geometry": str(spec.geometry),
            "gmsh_version": str(mesh["gmsh_version"]),
            "mesh_sha256": op.mesh_hash,
            "length_scale": spec.length_scale,
            "order": spec.order,
            "tetrahedra": op.k,
            "nodes_per_element": op.n,
            "substeps_per_half_step": self.steps,
            "dt": self.dt,
            "courant": spec.courant,
            "time_integrator": spec.time_integrator,
            "match_yee": spec.match_yee,
            "mesh_mode": "imported" if spec.geometry.suffix.lower() == ".msh" else "cad",
            "materials": json.dumps(materials),
            "boundaries": json.dumps(wall_ids),
            "impedance_sha256": json.dumps(wall_hashes),
        }
        if "mesh_sizing" in mesh:
            self.metadata["mesh_mode"] = "physics"
            self.metadata["mesh_sizing"] = str(mesh["mesh_sizing"])
        if self.ab is not None:
            self.metadata.update(
                fast_elements=int(np.count_nonzero(self.ab.strides == 1)),
                slow_elements=int(np.count_nonzero(self.ab.strides == 2)),
                yee_time_stride=2 if self.ab.edges_slow else 1,
            )
        logger.info(
            "DGTD %s: %d tetrahedra, P%d, %d substeps per Yee half step, dt=%g s",
            grid.name,
            op.k,
            spec.order,
            self.steps,
            self.dt,
        )
        if self.ab is not None:
            logger.info(
                "DGTD %s uses %s with %d elements at h, %d at 2h, and Yee edges at %dh",
                grid.name,
                spec.time_integrator,
                self.metadata["fast_elements"],
                self.metadata["slow_elements"],
                self.metadata["yee_time_stride"],
            )

    def write_mesh(self, path):
        """Publish a complete MSH file, preserving the input on preview of a saved mesh."""
        if path.resolve() == Path(self.metadata["geometry"]):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(output.name)
        try:
            with output:
                output.write(self.mesh["msh_file"])
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def write_hdf5(self, group, backend):
        group.attrs.update(self.metadata)
        group.attrs["backend"] = backend
        if self.ab is not None:
            group.create_dataset("element_time_stride", data=self.ab.strides, compression="gzip")
        for key in ("vertices", "tet", "tri", "tet_group", "tri_group"):
            group.create_dataset(key, data=self.mesh[key], compression="gzip", shuffle=True)
        for key in ("tet_names", "tri_names"):
            group[key] = [str(name) for name in self.mesh[key]]
        group["vertices"].attrs["units"] = "m"
        volume = group.create_dataset("volume_properties", data=self.volume_properties)
        volume.attrs["columns"] = [
            "relative_permittivity",
            "electric_conductivity_S_per_m",
            "relative_permeability",
            "magnetic_conductivity_ohm_per_m",
        ]
        if self.impedance_models:
            group["impedance_models"] = json.dumps(self.impedance_models)


class DGTDRuntime:
    def __init__(self, grid, backend):
        geometry = grid.dgtd_geometry
        op, link = geometry.op, geometry.link
        self.steps, self.dt = geometry.steps, geometry.dt
        grid.dgtd_backend = type(backend).__name__
        self.dynamic_wall = bool(op.history_size)
        edge_count = len(link.edge_ids)
        size = op.size + edge_count
        if size > np.iinfo(np.int32).max:
            raise ValueError("DGTD state exceeds kernel index range")
        self.state = state = backend.zeros(size)
        residual, rhs = backend.zeros(size), backend.zeros(size)
        trace = backend.zeros(link.drive.shape[0])
        # CUDA lifts warp-local face fluxes directly. OpenMP retains its
        # two-pass face buffer between its face and volume parallel loops.
        flux = None if isinstance(backend, CUDA) else backend.zeros(op.k * 4 * op.nf * 6)
        edges, edge_rhs = state[op.size :], rhs[op.size :]
        exterior_h = backend.zeros(len(link.h_ids))
        forcing = backend.zeros(edge_count)
        self.read_h = backend.fields(grid, "H", link.h_ids, exterior_h, store=False)
        self.external_curl = backend.matrix(link.curl, exterior_h, forcing)
        self.write_e = backend.fields(grid, "E", link.edge_ids, edges, store=True)
        self.drive = backend.matrix(link.drive, edges, trace)
        self.return_current = backend.matrix(link.feedback, state, edge_rhs, forcing)
        wall_storage = [backend.zeros(max(1, op.history_size)) for _ in range(2)]
        self.maxwell = backend.maxwell(op, state, trace, flux, rhs, wall_storage)
        self.stage = backend.integrator(state, residual, rhs)
        self.ab = None
        self.rk_graph = None
        if geometry.ab is not None:
            if isinstance(backend, CUDA):
                self.ab = CudaABStepper(
                    backend, op, link, geometry.ab, state, rhs, trace, forcing, wall_storage
                )
            else:
                self.ab = ABStepper(
                    backend, op, link, geometry.ab, state, rhs, trace, flux, forcing, wall_storage
                )
        elif isinstance(backend, CUDA):
            self.rk_batch = min(self.steps, 8)
            self.rk_graph = capture(backend, [self._rk_tick] * self.rk_batch)
        if isinstance(self.ab, CudaABStepper) and edge_count:
            self.read_e = self.ab.edge_reader(grid, link.edge_ids, edges)
        else:
            self.read_e = backend.fields(grid, "E", link.edge_ids, edges, store=False)
        self.sample = {}
        for field, (ids, matrix) in (("E", link.sample_e), ("H", link.sample_h)):
            samples = backend.zeros(len(ids))
            self.sample[field] = (
                backend.matrix(matrix, state[: op.size], samples),
                backend.fields(grid, field, ids, samples, store=True),
            )

    def _half_step(self):
        if self.ab is not None:
            self.ab.half_step(self._rk_tick)
        else:
            remaining = self.steps
            if self.rk_graph is not None:
                repeats, remaining = divmod(remaining, self.rk_batch)
                for _ in range(repeats):
                    self.rk_graph()
            for _ in range(remaining):
                self._rk_tick()

    def _rk_tick(self):
        for i, (a, b) in enumerate(zip(RK_A, RK_B)):
            self.drive()
            self.maxwell(i)
            self.return_current()
            self.stage(a, b, self.dt)
        if self.dynamic_wall:
            self.maxwell(5)

    def magnetic(self):
        # Exterior H is now at n+1/2. Hold its circulation over [n,n+1].
        # Integrate the interface E degrees of freedom with DG at every stage.
        self.read_e()
        self.read_h()
        self.external_curl()
        self._half_step()
        for action in self.sample["H"]:
            action()

    def electric(self):
        self._half_step()
        self.write_e()
        for action in self.sample["E"]:
            action()


class _DGTDUpdates:
    def update_magnetic(self):
        super().update_magnetic()
        self.dgtd.magnetic()

    def update_electric_a(self):
        super().update_electric_a()
        self.dgtd.electric()


class DGTDCpuUpdater(_DGTDUpdates, SubgridUpdater):
    def attach_dgtd(self):
        self.dgtd = DGTDRuntime(self.grid, OpenMP(config.get_model_config().ompthreads))


class DGTDCudaUpdater(_DGTDUpdates, CUDASubgridUpdater):
    def attach_dgtd(self):
        self.dgtd = DGTDRuntime(self.grid, CUDA(self))

    def cleanup(self):
        # Release the DG kernel and allocation references with the shared context current.
        self.dgtd = None
        super().cleanup()
