"""Measure source-free ringdown in a closed Yee cavity with a DGTD subgrid."""

import argparse
import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import gprMax as g
from gprMax import config
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.geometry import face_geometry, jacobians, mass_matrices, quadrature
from gprMax.solvers import Solver
from examples.dgtd._shared.runner import add_interface_matching, add_lts_levels


def _exterior_fractions(shape, link):
    """Yee dual volumes outside the DG box for each staggered component."""
    cells = np.moveaxis(np.indices(shape), 0, -1)
    unit = np.eye(3, dtype=int)

    def inside(offset):
        return np.all((cells - offset >= link.lo) & (cells - offset < link.hi), axis=-1)

    e, h = [], []
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        e.append(
            1
            - sum(
                inside(i * unit[a] + j * unit[b]).astype(float) for i in range(2) for j in range(2)
            )
            / 4
        )
        h.append(1 - (inside(0).astype(float) + inside(unit[c])) / 2)
    return e, h


def _leapfrog_energy(fields, fractions, dx, dt, magnetic_volume=None):
    """Post-step E^n and H^(n-1/2) in the lossless closed benchmark cavity."""
    result = 0.0
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        curl = (
            (np.roll(fields[b], -1, axis=a) - fields[b])
            - (np.roll(fields[a], -1, axis=b) - fields[a])
        ) / dx
        h = fields[3 + c]
        result += config.e0 * np.sum(fractions[0][c] * fields[c] ** 2)
        # The stagger correction contains the geometric incidence, even
        # when the stored magnetic mass differs from the dual volume.
        if magnetic_volume is None:
            result += config.m0 * np.sum(fractions[1][c] * h * (h - dt / config.m0 * curl))
        else:
            result += np.sum(
                config.m0 * fractions[1][c] * h**2 - dt * magnetic_volume[c] * h * curl
            )
    return 0.5 * dx**3 * result


def _magnetic_divergence(op, u, dx):
    """Dimensionless element-interior div(B) and normal jumps on two-sided DG faces."""
    permeability = 1 / op.bulk.inverse_mass(np.arange(op.k))[:, 3:]
    b = u[:, :, 3:] * permeability[:, None, :]
    if op.curved is not None:
        return _mapped_divergence(op, b, dx)
    div = np.einsum("krc,rij,kjc->ki", op.inverse, op.ref.derivative, b, optimize=True)
    volume = np.abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    div2 = volume @ np.sum(div * (div @ op.ref.mass), axis=1)
    b2 = volume @ np.sum(b * (op.ref.mass @ b), axis=(1, 2))
    k, f = np.where(op.plus[:, :, 0] >= 0)
    local = b[k[:, None], op.ref.faces[f]]
    neighbor = b.reshape(-1, 3)[op.plus[k, f]]
    jump = np.einsum("fc,fnc->fn", op.faces[k, f, :3], local - neighbor)
    area = op.faces[k, f, 3] * volume[k]
    mass = op.ref.triangle.mass
    jump2 = area @ np.sum(jump * (jump @ mass), axis=1)
    trace2 = area @ np.sum(local * (mass @ local), axis=(1, 2))
    if min(b2, trace2) > 0:
        return dict(
            dg_broken_div_b=float(dx * np.sqrt(max(0, div2) / b2)),
            dg_normal_b_jump=float(np.sqrt(max(0, jump2) / trace2)),
        )
    return {}


def _mapped_divergence(op, b, dx):
    """Evaluate physical div(B) and normal jumps without projecting either to nodes."""
    bary, w = quadrature(3, 2 * op.ref.order + 3 * op.geometry_order)
    v = op.ref.basis(bary)
    grad = v @ op.ref.derivative
    b2 = div2 = 0.0
    for start in range(0, op.k, 128):
        ids = np.arange(start, min(op.k, start + 128))
        j = jacobians(op, ids, bary)
        weights = w * abs(np.linalg.det(j))
        div = np.einsum("kqrc,rqn,knc->kq", np.linalg.inv(j), grad, b[ids], optimize=True)
        b2 += np.sum(weights[..., None] * (v @ b[ids]) ** 2)
        div2 += np.sum(weights * div**2)
    k, f = np.where(op.plus[:, :, 0] >= 0)
    c = op.curved
    _, normals, areas = face_geometry(op, k, f, c.bary)
    local = c.trace @ b[k[:, None], op.ref.faces[f]]
    other = c.trace @ b.reshape(-1, 3)[op.plus[k, f]]
    jump = np.sum(normals * (local - other), axis=-1)
    trace2 = np.sum((c.weights * areas)[..., None] * local**2)
    jump2 = np.sum(c.weights * areas * jump**2)
    if min(b2, trace2) > 0:
        return dict(
            dg_broken_div_b=float(dx * np.sqrt(div2 / b2)),
            dg_normal_b_jump=float(np.sqrt(jump2 / trace2)),
        )
    return {}


class SubgridEnergy:
    """Evaluate the subgrid invariant independently of the integration kernels."""

    def __init__(self, grid, dx):
        geometry = grid.dgtd_geometry
        self.link = link = geometry.link
        self.op = op = geometry.op
        self.dx = dx
        self.host_dt = grid.dt
        self.dg_dt = geometry.dt
        self.strides = geometry.strides
        self.active_strides = (
            tuple(map(int, np.unique(self.strides))) if self.strides is not None else (1,)
        )
        self.mass = mass_matrices(op, np.arange(op.k))
        self.weights = 0.5 / op.bulk.inverse_mass(np.arange(op.k))

        # The adjacent Yee H samples advance on the fine clock. Count each
        # exactly once, using its synchronised value in place of a host sample.
        electric, magnetic = _exterior_fractions(grid.Ex.shape, link)
        magnetic = np.array(magnetic)
        self.magnetic_volume = None
        if link.storage is not None:
            self.magnetic_volume = magnetic.copy()
            self.magnetic_volume.ravel()[link.h_ids] = 0
            electric = np.array(electric)
            for mass, storage in ((electric, link.storage.e), (magnetic, link.storage.h)):
                np.testing.assert_array_equal(mass.ravel()[storage.ids], storage.fraction)
                mass.ravel()[storage.ids] = storage.mass
        self.h_weights = 0.5 * dx**3 * config.m0 * magnetic.ravel()[link.h_ids]
        magnetic.ravel()[link.h_ids] = 0
        self.fractions = electric, magnetic

        self.state = np.zeros(op.size)
        self.rate = np.zeros(op.size)
        self.trace = np.zeros(link.drive.shape[0])
        self.curl = OpenMP(1).maxwell(
            op, self.state, self.trace, np.zeros(24 * op.k * op.nf), self.rate
        )

    def measure(self, fields, state, boundary_h):
        """Return DG, nonoverlapping and time-step-corrected energies in joules."""
        op, link = self.op, self.link
        self.state[:] = state[: op.size]
        u = self.state.reshape(op.k, op.n, 6)
        energy = np.sum(np.einsum("knc,knc->kc", u, self.mass @ u) * self.weights)
        exclusive = _leapfrog_energy(
            fields, self.fractions, self.dx, self.host_dt, self.magnetic_volume
        ) + energy
        exclusive += self.h_weights @ boundary_h**2
        if link.storage is not None and link.storage.e.lines is not None:
            # The field energy includes the full line mass. The stagger
            # term uses geometric incidence and therefore stays unchanged.
            for storage, values, scale in (
                (link.storage.e, fields[:3], config.e0),
                (link.storage.h, fields[3:], config.m0),
            ):
                samples = np.asarray(values).ravel()[storage.lines]
                if storage.groups is not None:
                    projected = np.zeros((len(storage.additions), 3, 3))
                    np.add.at(
                        projected, storage.groups, storage.projection[:, :, None] * samples[:, None, :]
                    )
                    exclusive += 0.5 * self.dx**3 * scale * np.einsum(
                        "bmi,bij,bmj->", projected, storage.additions, projected
                    )
                    continue
                exclusive += 0.5 * self.dx**3 * scale * np.einsum(
                    "bi,bij,bj->", samples, storage.additions, samples
                )

        # Evaluate the fast magnetic shear with the host-side Maxwell curl
        # and the slow shear with the exterior Yee electric stencil.
        edges = state[op.size :]
        rate = self.rate.reshape(op.k, op.n, 6)[:, :, 3:]
        fast = self.h_weights @ (link.faraday_shared @ edges) ** 2
        for stride in self.active_strides:
            self.state[:] = state[: op.size]
            if self.strides is not None:
                u[self.strides != stride, :, :3] = 0
            self.trace[:] = link.drive @ edges if stride == 1 else 0
            self.curl()
            squared = np.einsum("knc,knc->kc", rate, self.mass @ rate)
            fast += stride**2 * np.sum(squared * self.weights[:, 3:])
        self.state[:] = state[: op.size]
        outer_e = np.asarray(fields[:3]).ravel()[link.outer_e_ids]
        boundary_rate = link.faraday_exterior @ outer_e
        slow = 0.0
        if link.filter_weight:
            # Independently evaluate the DG part of the filtered slow curl
            # with the ordinary Maxwell kernel and zero volume fields.
            correction = link.filter_weight * (link.curl @ boundary_rate)
            boundary_rate += link.faraday_shared @ correction
            self.state.fill(0)
            self.trace[:] = link.drive @ correction
            self.curl()
            slow = np.sum(np.einsum("knc,knc->kc", rate, self.mass @ rate) * self.weights[:, 3:])
            self.state[:] = state[: op.size]
        slow += self.h_weights @ boundary_rate**2
        modified = exclusive - 0.25 * (self.dg_dt**2 * fast + self.host_dt**2 * slow)
        return energy, exclusive, modified


def run(
    output,
    order,
    steps,
    interval,
    gpu=None,
    *,
    host_courant=0.5,
    interface_matching="none",
    integrator="lts-verlet",
    lts_levels=4,
    graded=False,
    wide=False,
    loaded=False,
    pec=False,
    sphere=False,
    geometry_order="auto",
    mesh_refinement=False,
    probes=False,
    frequency_ghz=None,
):
    """Run the DGTD subgrid case, or the Yee-only vacuum reference when order is None."""
    if order is None and interface_matching != "none":
        raise ValueError("Interface matching requires a DGTD subgrid")
    if steps < 1 or interval < 1:
        raise ValueError("steps and interval must both be positive")
    if sphere and (loaded or pec or graded or order is None):
        raise ValueError("The PEC sphere requires a dedicated DGTD inclusion case")
    if loaded and pec:
        raise ValueError("Choose either a dielectric or PEC inclusion")
    if graded and (order is None or loaded or pec):
        raise ValueError("The graded mesh requires a vacuum DGTD subgrid")
    if order is None and (loaded or pec):
        raise ValueError("The half-cell inclusion requires a conforming DG mesh")
    method = "yee" if order is None else "dgtd_subgrid"
    dx = 0.003
    if wide and (order is None or graded or loaded or pec or probes):
        raise ValueError("The wide box requires vacuum or the centered sphere without probes")
    half_width = 4 if wide else 1
    inner = np.array([[10 - half_width] * 3, [10 + half_width] * 3]) * dx
    source = (1 if wide else 4, 6, 7)
    scene = g.Scene()
    scene.add(g.Domain(p1=(20 * dx,) * 3))
    scene.add(g.Discretisation(p1=(dx,) * 3))
    scene.add(g.TimeStepStabilityFactor(f=host_courant))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.TimeWindow(iterations=steps))
    frequency = 4e9 if loaded or pec or sphere else 8e9
    if frequency_ghz is not None:
        if not np.isfinite(frequency_ghz) or frequency_ghz <= 0:
            raise ValueError("Source frequency must be finite and positive")
        frequency = frequency_ghz * 1e9
    scene.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=frequency))
    stop = 3.2 / frequency
    scene.add(
        g.HertzianDipole(
            p1=tuple(dx * np.asarray(source)), polarisation="z", waveform_id="pulse", start=0, stop=stop
        )
    )
    if probes:
        for name, indices in (("west", (5, 8, 10)), ("east", (14, 13, 11))):
            scene.add(g.Rx(id=name, p1=tuple(dx * np.asarray(indices)), outputs=("Ex", "Ey", "Ez")))
    if order is not None:
        region = g.SubGridDGTD(*inner, interface_matching=interface_matching)
        if sphere:
            region.add(g.Sphere(p1=(10 * dx,) * 3, r=0.5 * half_width * dx, material_id="pec"))
        if loaded:
            scene.add(g.Material(id="dielectric", er=4, mr=1, se=0, sm=0))
        if loaded or pec:
            region.add(
                g.Box(
                    p1=(9.5 * dx,) * 3,
                    p2=(10.5 * dx,) * 3,
                    material_id="pec" if pec else "dielectric",
                )
            )
        if sphere:
            region.add(g.DGTDMesh("coarse", max_frequency=8e9, geometry_order=geometry_order))
        elif graded:
            region.add(
                g.GmshGeometry(
                    Path(__file__).with_name("graded.geo"), length_scale=1e-3, origin=inner[0]
                )
            )
            region.add(g.DGTDMesh(preset=None, geometry_order=geometry_order))
        else:
            region.add(
                g.DGTDMesh(
                    "coarser",
                    max_frequency=8e9,
                    min_size=dx,
                    max_size=2 * dx,
                    geometry_order=geometry_order,
                )
            )
        region.add(
            g.DGTDSolver(
                field_order=order,
                time_integrator=integrator,
                lts_levels=lts_levels,
                mesh_refinement=mesh_refinement,
            )
        )
        scene.add(region)
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / ("yee" if order is None else f"dgtd_subgrid_p{order}")
    if any(prefix.with_suffix(ext).exists() for ext in (".csv", ".json", ".h5")):
        raise FileExistsError(f"Choose a new output directory for {prefix.name}")
    report = dict(
        method=method,
        order=order,
        host_steps_requested=steps,
        box_cells=2 * half_width if order is not None else None,
        source_index=source,
        source_stop_s=stop,
        sample_interval=interval,
        backend="OpenMP" if gpu is None else "CUDA",
        precision="double",
        host_courant=host_courant,
        dielectric_inclusion=loaded,
        graded=graded,
        pec_inclusion=pec,
        pec_sphere=sphere,
        sphere_radius_m=0.5 * half_width * dx if sphere else None,
        source_frequency_hz=frequency,
    )
    original = Solver._solve

    class GrowthDetected(Exception):
        """Stop before overflow and keep the observed trajectory."""

    def measured(solver, iterator):
        grid = solver.updates.grid
        if hasattr(grid, "dgtd_pilot"):
            return original(solver, iterator)
        dg = solver.dgtd
        report.update(
            host_dt_s=grid.dt,
            source_frequency_hz=frequency,
            host_spacing_m=dx,
            host_cells=[20, 20, 20],
            growth_energy_factor=1e6,
        )
        if dg is not None:
            monitor = SubgridEnergy(grid, dx)
            op = monitor.op
            report.update(tetrahedra=op.k, dg_steps_per_host=2 * dg.steps, mesh_hash=op.mesh_hash)
            report.update(
                geometry_order=op.geometry_order,
                curved_tetrahedra=0 if op.curved is None else len(op.curved.ids),
            )
            if "refinement" in op.mesh:
                refinement = op.mesh["refinement"]
                report.update(
                    base_tetrahedra=refinement["base_tetrahedra"],
                    refinement=refinement["passes"][0]["reason"],
                )
            if monitor.strides is not None:
                report["slow_tetrahedra"] = int(np.count_nonzero(monitor.strides > 1))
                report["stride_counts"] = {
                    str(int(s)): int(n)
                    for s, n in zip(*np.unique(monitor.strides, return_counts=True))
                }
            metadata = grid.dgtd_geometry.metadata
            keys = (
                "interface_flux",
                "interface_time",
                "interior_flux",
                "yee_trace",
                "interface_matching",
                "interface_matching_requested",
                "interface_matching_reason",
                "interface_matching_rows",
                "interface_matching_version",
                "phase_correction",
                "time_integrator",
                "lts_levels",
                "yee_exchange",
                "exchange_filter_s2",
                "magnetic_space",
            )
            report.update((key, metadata[key]) for key in keys)
        with prefix.with_suffix(".csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                (
                    "step",
                    "time_s",
                    "yee_field_energy_J",
                    "dg_field_energy_J",
                    "exclusive_leapfrog_energy_J",
                    "modified_energy_J",
                )
            )

            def sampled():
                peak = 0.0
                for i in iterator:
                    yield i
                    n = i + 1
                    if n > 1 and n % interval and n != steps:
                        continue
                    with np.errstate(over="ignore", invalid="ignore"):
                        yee = 0.0
                        fields = []
                        for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
                            field = (
                                getattr(grid, name)
                                if gpu is None
                                else getattr(grid, name + "_dev").get()
                            )
                            factor = config.e0 if name[0] == "E" else config.m0
                            fields.append(field)
                            yee += 0.5 * dx**3 * factor * np.sum(field**2)
                        if dg is None:
                            energy = 0.0
                            exclusive = modified = _leapfrog_energy(
                                fields, ((1,) * 3, (1,) * 3), dx, grid.dt
                            )
                        else:
                            state = dg.state if gpu is None else dg.state.get()
                            h = dg.boundary_h if gpu is None else dg.boundary_h.get()
                            energy, exclusive, modified = monitor.measure(fields, state, h)
                            if n == steps:
                                u = monitor.state.reshape(op.k, op.n, 6)
                                report.update(_magnetic_divergence(op, u, dx))
                    writer.writerow((n, n * grid.dt, yee, energy, exclusive, modified))
                    file.flush()
                    level = yee + energy
                    report["last_sample_step"] = n
                    if n * grid.dt <= stop + 2 * interval * grid.dt:
                        peak = max(peak, level)
                        report["reference_peak_J"] = float(peak)
                    if not np.isfinite([level, exclusive, modified]).all() or (
                        peak > 0 and level > 1e6 * peak
                    ):
                        report["outcome"] = "growth threshold exceeded"
                        raise GrowthDetected
                if peak <= 0:
                    raise ValueError("Cavity pulse did not excite measurable fields")
                report["outcome"] = "completed"

            original(solver, sampled())

    with patch.object(Solver, "_solve", measured):
        try:
            g.run(
                scenes=[scene],
                outputfile=prefix,
                cpu_precision="double",
                gpu_precision="double",
                gpu=None if gpu is None else [gpu],
                hide_progress_bars=True,
            )
        except GrowthDetected:
            pass
    prefix.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--geometry-order", choices=("auto", "1", "2", "3"), default="auto")
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument(
        "--probes", action="store_true", help="Record two exterior Yee probes at every host step"
    )
    parser.add_argument(
        "--frequency-ghz", type=float, help="Override the Ricker frequency on the same cavity mesh"
    )
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--host-courant", type=float, default=0.5)
    parser.add_argument("--integrator", choices=("verlet", "lts-verlet"), default="lts-verlet")
    parser.add_argument(
        "--mesh-refinement",
        action=argparse.BooleanOptionalAction,
        help="Run the default refinement pilot (enabled for the sphere)",
    )
    inclusion = parser.add_mutually_exclusive_group()
    inclusion.add_argument(
        "--sphere",
        action="store_true",
        help="Insert a PEC sphere of radius one quarter the box side",
    )
    parser.add_argument("--wide", action="store_true", help="Use the eight-cell box")
    inclusion.add_argument(
        "--graded", action="store_true", help="Use short edges in the vacuum subgrid"
    )
    inclusion.add_argument(
        "--pec", action="store_true", help="Use an ideal PEC inclusion and the loaded-cavity pulse"
    )
    inclusion.add_argument(
        "--loaded",
        action="store_true",
        help="Insert a 3 mm lossless cube of relative permittivity 4",
    )
    parser.add_argument("--output", type=Path, help="Defaults to runs/subgrid_stability/<case>")
    add_lts_levels(parser)
    add_interface_matching(parser)
    args = parser.parse_args()
    case = "sphere" if args.sphere else "pec" if args.pec else "loaded" if args.loaded else "vacuum"
    result = run(
        args.output or Path("runs/subgrid_stability") / case,
        args.order,
        args.steps,
        args.interval,
        args.gpu,
        host_courant=args.host_courant,
        interface_matching=args.interface_matching,
        integrator=args.integrator,
        lts_levels=args.lts_levels,
        graded=args.graded,
        loaded=args.loaded,
        pec=args.pec,
        sphere=args.sphere,
        mesh_refinement=args.sphere if args.mesh_refinement is None else args.mesh_refinement,
        wide=args.wide,
        geometry_order="auto" if args.geometry_order == "auto" else int(args.geometry_order),
        probes=args.probes,
        frequency_ghz=args.frequency_ghz,
    )
    print(f"{result['method']}: {result['outcome']} at host step {result['last_sample_step']}")
    sys.exit(0 if result["outcome"] == "completed" else 1)
