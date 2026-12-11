"""Measure source-free ringdown in a closed Yee cavity with a DGTD subgrid."""

import argparse
import csv
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import gprMax as g
from gprMax import config
from gprMax.dgtd.runtime import DGGeometry
from gprMax.solvers import Solver


def run(output, method, order, steps, interval, gpu=None, host_courant=None, loaded=False, diagnostic_no_absorber=False):
    if steps < 1 or interval < 1:
        raise ValueError("steps and interval must both be positive")
    if method not in ("direct", "huygens", "yee"):
        raise ValueError("Choose direct, huygens or the Yee reference")
    if diagnostic_no_absorber and method != "huygens":
        raise ValueError("The absorber-off control requires a Huygens subgrid")
    if host_courant is None:
        host_courant = 0.5 if method == "direct" else 1.0
    dx = 0.003
    inner = np.array([[9, 9, 9], [11, 11, 11]]) * dx
    scene = g.Scene()
    scene.add(g.Domain(p1=(20 * dx,) * 3))
    scene.add(g.Discretisation(p1=(dx,) * 3))
    scene.add(g.TimeStepStabilityFactor(f=host_courant))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.TimeWindow(iterations=steps))
    frequency = 4e9 if loaded else 8e9
    scene.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=frequency))
    stop = 3.2 / frequency
    scene.add(g.HertzianDipole(p1=(4 * dx, 6 * dx, 7 * dx), polarisation="z",
                              waveform_id="pulse", start=0, stop=stop))
    if loaded:
        scene.add(g.Material(id="dielectric", er=4, mr=1, se=0, sm=0))
        inclusion = g.Box(p1=(9.5 * dx,) * 3, p2=(10.5 * dx,) * 3, material_id="dielectric")
        if method == "yee":
            raise ValueError("The half-cell dielectric inclusion requires a conforming DG mesh")
    if method != "yee":
        if method == "huygens":
            region = g.SubGridDGTD(*inner, coupling="huygens", pml_separation_m=dx)
            region.add(g.PMLThickness(thickness_m=3 * dx))
        else:
            region = g.SubGridDGTD(*inner)
        if loaded:
            region.add(inclusion)
        region.add(g.DGTDMesh("coarser", max_frequency=8e9, min_size=dx, max_size=2 * dx))
        region.add(g.DGTDSolver(field_order=order))
        scene.add(region)
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / ("yee" if method == "yee" else f"{method}_p{order}")
    if diagnostic_no_absorber:
        prefix = prefix.with_name(prefix.name + "_no_absorber")
    if any(prefix.with_suffix(ext).exists() for ext in (".csv", ".json", ".h5")):
        raise FileExistsError(f"Choose a new output directory for {prefix.name}")
    report = dict(method=method, order=order, host_steps_requested=steps, source_stop_s=stop,
                  sample_interval=interval, backend="OpenMP" if gpu is None else "CUDA", precision="double",
                  host_courant=host_courant, dielectric_inclusion=loaded, source_frequency_hz=frequency)
    original = Solver._solve

    class GrowthDetected(Exception):
        """Stop before overflow and keep the observed trajectory."""

    def measured(solver, iterator):
        grid = solver.updates.grid
        dg = solver.direct_dgtd
        report.update(host_dt_s=grid.dt, source_frequency_hz=frequency,
                      host_spacing_m=dx, host_cells=[20, 20, 20], growth_energy_factor=1e6)
        if dg is not None:
            op = grid.dgtd_geometry.op
            det = np.abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
            weights = 0.5 * det[:, None] / op.bulk.inverse_mass(np.arange(op.k))
            report.update(tetrahedra=op.k, dg_steps_per_host=2 * dg.steps, mesh_hash=op.mesh_hash)
            metadata = grid.dgtd_geometry.metadata
            keys = ("interface_flux", "interface_time") if method == "direct" else (
                "huygens_filter", "absorber", "local_absorber", "is_os_sep"
            )
            report.update((key, metadata[key]) for key in keys)
        # Monitor the two grids separately because the Huygens overlap carries two fields.
        # The Yee value is a positive staggered field norm on the stored grid.
        with prefix.with_suffix(".csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("step", "time_s", "yee_field_energy_J", "dg_field_energy_J"))

            def sampled():
                peak = 0.0
                for i in iterator:
                    yield i
                    n = i + 1
                    if n > 1 and n % interval and n != steps:
                        continue
                    with np.errstate(over="ignore", invalid="ignore"):
                        yee = 0.0
                        for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
                            field = getattr(grid, name) if gpu is None else getattr(grid, name + "_dev").get()
                            factor = config.e0 if name[0] == "E" else config.m0
                            yee += 0.5 * dx**3 * factor * np.sum(field**2)
                        energy = 0.0
                        if dg is not None:
                            u = dg.state[:op.size]
                            u = (u if gpu is None else u.get()).reshape(op.k, op.n, 6)
                            energy = np.sum(np.einsum("knc,knc->kc", u, op.ref.mass @ u) * weights)
                    writer.writerow((n, n * grid.dt, yee, energy))
                    file.flush()
                    level = yee + energy
                    report["last_sample_step"] = n
                    if n * grid.dt <= stop + 2 * interval * grid.dt:
                        peak = max(peak, level)
                        report["reference_peak_J"] = float(peak)
                    if not np.isfinite(level) or (peak > 0 and level > 1e6 * peak):
                        report["outcome"] = "growth threshold exceeded"
                        raise GrowthDetected
                if peak <= 0:
                    raise ValueError("Cavity pulse did not excite measurable fields")
                report["outcome"] = "completed"

            original(solver, sampled())

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(Solver, "_solve", measured))
        if diagnostic_no_absorber:
            # Use the same mesh, step and PEC cap. Disable damping only after
            # geometry setup so this control cannot change the DG step count.
            prepare = DGGeometry.__init__

            def prepare_control(geometry, grid):
                prepare(geometry, grid)
                geometry.huygens.loss_rate.fill(0)
                geometry.metadata.update(absorber="diagnostic_off", local_absorber="none")

            hooks.enter_context(patch.object(DGGeometry, "__init__", prepare_control))
        try:
            g.run(scenes=[scene], outputfile=prefix, cpu_precision="double", gpu_precision="double",
                  gpu=None if gpu is None else [gpu], hide_progress_bars=True)
        except GrowthDetected:
            pass
    prefix.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coupling", choices=("direct", "huygens"), default="direct")
    parser.add_argument("--order", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--host-courant", type=float, help="Defaults to 0.5 for direct and 1 for Huygens")
    parser.add_argument("--loaded", action="store_true", help="Insert a 3 mm lossless cube of relative permittivity 4")
    parser.add_argument("--diagnostic-no-absorber", action="store_true",
                        help="Run the Huygens absorber-off control under a separate filename")
    parser.add_argument("--output", type=Path, help="Defaults to runs/subgrid_stability/<case>")
    args = parser.parse_args()
    case = args.coupling + ("_loaded" if args.loaded else "")
    result = run(args.output or Path("runs/subgrid_stability") / case, args.coupling, args.order,
                 args.steps, args.interval, args.gpu, host_courant=args.host_courant, loaded=args.loaded,
                 diagnostic_no_absorber=args.diagnostic_no_absorber)
    print(f"{result['method']}: {result['outcome']} at host step {result['last_sample_step']}")
    sys.exit(0 if result["outcome"] == "completed" else 1)
