"""Compare finite-box Ez waveforms with an all-Yee run at full host Courant.

The z dipole and both probes share an axial line of Ez edges through a cubic
insert. The incident-side residual includes all six faces, edges, corners and the
dipole near field. For a plane-wave reflection coefficient use the planar study.
Geometry is fixed in cells, so varying dx changes electrical size as well as
wavelength sampling. Eight-cell PMLs terminate the exterior on all six faces.
"""

from argparse import ArgumentParser
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g
from testing.dgtd.subgrid_interface_matching.compare import mesh
from testing.dgtd.subgrid_interface_matching.diagnostics import write_rows

from .profiles import use_profile, weights

MID = np.array([30, 24, 24])
# Probes lie five cells from the default four-cell insert.
PROBES = MID + np.array([[-7, 0, 0], [7, 0, 0]])
SOURCE = MID - [16, 0, 0]


def _scene(er, se, dx, frequency, steps, coupled, half_width, native, *, refinement=1):
    """Build the same physical source, box, probe and PML geometry on a finer grid."""
    scene = g.Scene()
    for obj in (
        g.Domain(p1=tuple(2 * MID * dx)),
        g.Discretisation(p1=(dx / refinement,) * 3),
        g.TimeWindow(iterations=steps),
        g.TimeStepStabilityFactor(f=1.0),
        g.OMPThreads(n=2),
        g.PMLThickness(thickness=8 * refinement),
        g.Material(id="background", er=er, mr=1, se=se, sm=0),
        g.Box(p1=(0.0,) * 3, p2=tuple(2 * MID * dx), material_id="background"),
        g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=frequency),
        g.HertzianDipole(p1=tuple(SOURCE * dx), polarisation="z", waveform_id="pulse"),
    ):
        scene.add(obj)
    for name, point in zip(("upstream", "downstream"), PROBES):
        scene.add(g.Rx(id=name, p1=tuple(point * dx), outputs=("Ez",)))
    if coupled:
        region = g.SubGridDGTD(
            tuple((MID - half_width) * dx),
            tuple((MID + half_width) * dx),
            interface_matching="auto",
        )
        if native:
            region.add(
                g.Box(
                    p1=tuple((MID - half_width) * dx),
                    p2=tuple((MID + half_width) * dx),
                    material_id="background",
                )
            )
        region.add(
            g.DGTDMesh("coarser", max_frequency=3 * frequency, geometry_order=1, match_yee=native)
        )
        region.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
        scene.add(region)
    return scene


def _run(
    stem,
    gpu,
    er,
    se,
    dx,
    frequency,
    steps,
    n,
    joint=False,
    half_width=2,
    candidate=None,
    native=False,
):
    coupled = n is not None
    scene = _scene(er, se, dx, frequency, steps, coupled, half_width, native)
    if candidate is None:
        rows = weights(n, er, se, dx, joint) if coupled else None
        transverse = None
    else:
        rows, transverse = candidate
    context = nullcontext()
    if coupled and not native:
        lattice = mesh(size=np.full(3, 2 * half_width), spacing=dx, midpoint=MID)
        lattice["tet_names"] = np.array(["background"])
        context = patch("gprMax.dgtd.runtime.read_mesh", return_value=lattice)
    with context, use_profile(rows, transverse):
        g.run(
            scenes=[scene],
            outputfile=stem,
            gpu=[gpu] if gpu is not None else None,
            gpu_precision="double",
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )
    with h5py.File(stem.with_suffix(".h5")) as h:
        dt = float(h.attrs["dt"])
        np.testing.assert_allclose(dt, dx / (np.sqrt(3) * g.config.c), rtol=1e-12, atol=0)
        np.testing.assert_allclose(h.attrs["dx_dy_dz"], [dx] * 3, rtol=1e-12, atol=0)
        field = []
        for i, point in enumerate(PROBES, 1):
            rx = h[f"rxs/rx{i}"]
            np.testing.assert_allclose(rx.attrs["Position"], point * dx)
            field.append(rx["Ez"][:])
        data = np.array(field)
        if (
            data.shape != (2, steps)
            or data.dtype != np.float64
            or not np.isfinite(data).all()
            or not np.all(data.any(axis=1))
        ):
            raise ValueError(f"Invalid receiver records in {stem}")
        if not coupled:
            if "dgtd" in h:
                raise ValueError("Unexpected subgrid in the all-Yee reference")
            return data, {}
        dg = h["dgtd"]
        a = dg.attrs
        np.testing.assert_allclose(dg["volume_properties"][:], [[er, se, 1, 0]])
        np.testing.assert_allclose(a["yee_electric_loss_rate"], se / (g.config.e0 * er))
        if n:
            np.testing.assert_array_equal(dg["yee_storage/rows"][:], rows)
            if transverse is not None:
                np.testing.assert_array_equal(dg["yee_storage/transverse"][:], transverse)
        elif "yee_storage" in dg or a["interface_matching"] != "none":
            raise ValueError("Expected geometric Whitney control")
        if a["field_precision"] != "double" or a["interface_matching_rows"] != (n or 1):
            raise ValueError(f"Unexpected precision or matching profile in {stem}")
        return data, {
            "profile": a["interface_matching"],
            "mesh": a["mesh_sha256"],
            "backend": a["backend"],
            "dt_s": dt,
            "substeps": 2 * int(a["substeps_per_half_step"]),
            "exchange_filter_s2": a["exchange_filter_s2"],
        }


def compare(
    folder: Path,
    gpu: int | None,
    er: float,
    se: float,
    dx: float,
    frequency: float,
    profiles: list[int],
    joint=False,
    cells=4,
    candidates=None,
    native=False,
):
    """Yield unaligned relative L2 errors for one material, spacing and Ricker frequency.

    Input units are S/m, metres and Hz. Each residual uses the entire recording
    and the corresponding reference at the same position, with no time shift.
    """
    if not np.isfinite([er, se, dx, frequency]).all() or min(er, dx, frequency) <= 0 or se < 0:
        raise ValueError("Use finite positive er, dx and frequency, and finite nonnegative se")
    # The Ricker peak occurs at sqrt(2)/f. Record the symmetric pulse plus
    # the path from the source to the far face and back to the upstream probe.
    half_width = cells // 2
    path = 2 * (MID[0] + half_width) - SOURCE[0] - PROBES[0, 0]
    dt = dx / (np.sqrt(3) * g.config.c)
    steps = 1 + int(
        np.ceil((2 * np.sqrt(2) / frequency + path * dx * np.sqrt(er) / g.config.c) / dt)
    )
    index = np.sqrt(er - 1j * se / (2 * np.pi * frequency * g.config.e0))
    phase_cells = g.config.c / (frequency * dx * index.real)
    folder.mkdir()
    args = gpu, er, se, dx, frequency, steps
    reference, _ = _run(folder / "yee", *args, None, half_width=half_width, native=native)
    norm = np.linalg.norm(reference, axis=1)
    peak = np.abs(reference[1])
    mesh_hash = None
    for n in profiles:
        candidate = candidates[n] if candidates and n else None
        data, info = _run(folder / f"rows{n}", *args, n, joint, half_width, candidate, native)
        if mesh_hash is not None and info["mesh"] != mesh_hash:
            raise ValueError("Mesh changed across profiles")
        mesh_hash = info["mesh"]
        up, down = np.linalg.norm(data - reference, axis=1) / norm
        transmitted = np.abs(data[1])
        yield dict(
            case=folder.name,
            cells=cells,
            er=er,
            se_S_m=se,
            dx_m=dx,
            frequency_Hz=frequency,
            phase_cells=phase_cells,
            steps=steps,
            rows=n,
            upstream_residual=up,
            transmission_error=down,
            peak_ratio=transmitted.max() / peak.max(),
            peak_shift_steps=transmitted.argmax() - peak.argmax(),
            **info,
        )


def main():
    """Run the Cartesian product of the material and pulse parameters."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--er", type=float, nargs="+", default=[4])
    parser.add_argument("--se", type=float, nargs="+", default=[0.05], help="S/m")
    parser.add_argument("--dx", type=float, nargs="+", default=[0.003], help="metres")
    parser.add_argument("--frequency", type=float, nargs="+", default=[1.5e9], help="Hz")
    parser.add_argument("--rows", type=int, nargs="+", choices=(0, 3, 4), default=[0, 3, 4])
    parser.add_argument("--joint", action="store_true", help="Use the joint pulse and planar fits")
    parser.add_argument("--cells", type=int, default=4, choices=(4, 6, 8))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for i, case in enumerate(product(args.er, args.se, args.dx, args.frequency)):
        folder = args.output / f"case{i:04d}"
        print(folder.name, *case, flush=True)
        results.extend(compare(folder, args.gpu, *case, args.rows, args.joint, args.cells))
        write_rows(args.output / "metrics.csv", results)


if __name__ == "__main__":
    main()
