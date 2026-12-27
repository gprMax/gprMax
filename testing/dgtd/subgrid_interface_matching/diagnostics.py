"""Manufactured trace accuracy and empty-box field reflection on the benchmark geometry."""

import argparse
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g
from gprMax.dgtd.coupling import YeeCoupling, _quadrature
from examples.dgtd.pec_sphere.sampling import FREQ
from examples.dgtd._shared.runner import add_interface_matching, add_lts_levels
from examples.dgtd_subgrid.pec_sphere.host import INNER_LO, SPACING, build_host
from examples.dgtd_subgrid.pec_sphere.run_dgtd import build_scene


def write_rows(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def projection_rows(link, op, grid):
    """Compare projected traces to the continuous tangential field by quadrature."""
    component, *index = np.unravel_index(link.edge_ids, (3, *grid.Ex.shape))
    dl = np.asarray(grid.dl)
    xyz = (np.array(index).T + np.eye(3)[component] / 2) * dl
    k, f = np.asarray(op.yee).T
    ref = op.ref.triangle
    vertices = np.array([np.delete(op.xyz[i], j, axis=0) for i, j in op.yee])
    bary, weights = _quadrature(12)
    points = bary @ vertices
    normals = op.faces[k, f, :3]
    det = abs(np.linalg.det(op.xyz[k, 1:] - op.xyz[k, :1]))
    areas = op.faces[k, f, 3] * det
    test = ref.basis(bary)
    for angle in (0, 30, 45, 60):
        radians = np.deg2rad(angle)
        direction = np.array([np.cos(radians), np.sin(radians), 0.0])
        for label, field in (
            ("z", np.array([0, 0, 1.0])),
            ("in_plane", np.array([-direction[1], direction[0], 0.0])),
        ):
            tangential = field - (normals @ field)[:, None] * normals
            for frequency in FREQ:
                wave = 2 * np.pi * frequency / 299792458
                # Integrate the input plane wave along the actual Yee electric edge.
                edge = field[component] * np.exp(1j * wave * (xyz @ direction))
                edge *= np.sinc(wave * dl[component] * direction[component] / (2 * np.pi))
                nodes = (link.drive @ edge).reshape(len(k), op.nf, 3)
                exact = (
                    np.exp(1j * wave * (points @ direction))[:, :, None] * tangential[:, None, :]
                )
                residual = np.sum(abs(test @ nodes - exact) ** 2, axis=2)
                norm = np.sum(abs(exact) ** 2, axis=2)
                yield dict(
                    trace=link.trace_type,
                    azimuth_deg=angle,
                    polarization=label,
                    frequency_GHz=frequency / 1e9,
                    relative_L2=np.sqrt((areas @ residual @ weights) / (areas @ norm @ weights)),
                )


def measure_projection(output, interface_matching="none"):
    rows = []
    original = YeeCoupling.__init__

    def examine(link, op, grid, eps0):
        original(link, op, grid, eps0)
        rows.extend(projection_rows(link, op, grid))

    with tempfile.TemporaryDirectory() as directory, patch.object(YeeCoupling, "__init__", examine):
        g.run(
            scenes=[
                build_scene(
                    interface_matching=interface_matching,
                    host_courant=1.0,
                    boundary_size=0.004,
                    geometry_order=1,
                    mesh_refinement=False,
                    integrator="verlet",
                )
            ],
            geometry_only=True,
            outputfile=Path(directory) / "trace",
            log_level=40,
        )
    write_rows(output / "projection.csv", rows)


def measure_reflection(
    output, gpu, integrator="verlet", lts_levels=4, *, interface_matching="none", host_courant=0.5,
    probe_offset=None,
):
    """Local field reflected by the finite empty box, normalized to the native Yee incident trace."""
    if probe_offset is None:
        probe_offset = 3 if interface_matching == "none" else 5
    if interface_matching != "none" and probe_offset < 5:
        raise ValueError("Use a probe five cells away for matched runs")
    near = INNER_LO[0] - probe_offset * SPACING
    rows = []
    for angle in (0, 45):
        signals = {}
        for method in ("yee", "dgtd_subgrid"):
            if method == "yee":
                scene = build_host(azimuth=angle)
                scene.add(g.TimeStepStabilityFactor(f=host_courant))
            else:
                scene = build_scene(
                    empty=True,
                    boundary_size=0.004,
                    geometry_order=1,
                    mesh_refinement=False,
                    azimuth=angle,
                    host_courant=host_courant,
                    interface_matching=interface_matching,
                    integrator=integrator,
                    lts_levels=lts_levels,
                )
            location = (near, near if angle else 0.060, 0.060)
            scene.add(g.Rx(id="incident_side", p1=location, outputs=("Ez",)))
            stem = output / f"probe_{angle}_{method}"
            g.run(
                scenes=[scene],
                gpu=[gpu] if gpu is not None else None,
                outputfile=stem,
                cpu_precision="double",
                gpu_precision="double",
                hide_progress_bars=True,
                log_level=40,
            )
            with h5py.File(stem.with_suffix(".h5")) as h:
                if method == "dgtd_subgrid":
                    a = h["dgtd"].attrs
                    settings = dict(
                        interface_matching=a["interface_matching"],
                        probe_offset_cells=probe_offset,
                        time_integrator=a["time_integrator"],
                        lts_levels=int(a["lts_levels"]),
                        order=int(a["order"]),
                        geometry_order=int(a["geometry_order"]),
                        yee_trace=a["yee_trace"],
                        tetrahedra=int(a["tetrahedra"]),
                        mesh_hash=a["mesh_sha256"],
                    )
                rx = next(iter(h["rxs"].values()))
                ez = rx["Ez"][:]
                t = np.arange(len(ez)) * h.attrs["dt"]
                signals[method] = np.exp(-2j * np.pi * FREQ[:, None] * t) @ ez
        power = np.abs(signals["yee"]) ** 2
        if not np.isfinite(power).all() or power.min() <= 0 or power.min() < 1e-4 * power.max():
            raise ValueError("Invalid or weak incident-side reference spectrum")
        reflected = (signals["dgtd_subgrid"] - signals["yee"]) / signals["yee"]
        if not np.isfinite(reflected).all():
            raise ValueError("Invalid incident-side spectrum")
        for freq, ratio in zip(FREQ, reflected):
            rows.append(
                dict(
                    host_courant=host_courant,
                    interface_matching_requested=interface_matching,
                    **settings,
                    azimuth_deg=angle,
                    frequency_GHz=freq / 1e9,
                    relative_amplitude=abs(ratio),
                    phase_deg=np.angle(ratio, deg=True),
                )
            )
    write_rows(output / "reflection.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", choices=("projection", "reflection"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/subgrid_interface_matching/diagnostics")
    )
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--integrator", choices=("verlet", "lts-verlet"), default="verlet")
    add_lts_levels(parser)
    add_interface_matching(parser)
    parser.add_argument("--host-courant", type=float, default=0.5)
    parser.add_argument(
        "--probe-offset", type=int, choices=(3, 5),
        help="Distance from the box in host cells. Use 5 for all comparisons involving broadband.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.measurement == "projection":
        measure_projection(args.output, args.interface_matching)
    else:
        measure_reflection(
            args.output,
            args.gpu,
            args.integrator,
            args.lts_levels,
            interface_matching=args.interface_matching,
            host_courant=args.host_courant,
            probe_offset=args.probe_offset,
        )
