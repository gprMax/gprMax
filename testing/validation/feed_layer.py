"""Compare the magnetic field in the first exterior layer with the exact cavity field.

Run python -m testing.validation.feed_layer --csv layer.csv from the repository root.
The receivers are at mapped tetrahedron barycentres of the original mesh.
With --sizing-study, keep those probes fixed during remeshing and check
three additional rings. Errors are discrete norms, without volume weighting.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

import gprMax as g
from gprMax.dgtd.geometry import geometry_basis
from gprMax.dgtd.operator import read_mesh
from testing.validation.cylindrical_feed import (
    DECAY_RATE, FEED_RADIUS, FREQUENCIES_GHZ, LENGTH, RADII, Z0, analytical_solution, build_scene,
)
from testing.validation.feed_polynomial import lateral_neighbors


def reference_probes(root):
    scene = build_scene(root, 3.5, 2)
    mesh = read_mesh(scene.dgtd_domain.make_spec())
    gap = mesh["tet_names"][mesh["tet_group"]] == "feed"
    side = lateral_neighbors(mesh["tet"], gap, mesh["vertices"][:, 2])
    nodes = mesh["vertices"][mesh["tet10"][side]]
    return (geometry_basis(2).basis(np.full((1, 4), 0.25)) @ nodes)[:, 0]


def ring_probes():
    angles = 2 * np.pi * (np.arange(48) + 0.37) / 48
    z = np.concatenate([r * np.exp(1j * angles) for r in (0.0042, 0.0046, 0.0052)])
    return np.column_stack((z.real, z.imag, np.full(len(z), LENGTH / 2)))


def run(root, order, promote, gpu, probes, h_mm=3.5, local_mm=None, sizing=False):
    scene = build_scene(root, h_mm, 2, order=order, promote=promote, local_mm=local_mm)
    mesh = read_mesh(scene.dgtd_domain.make_spec())
    gap = mesh["tet_names"][mesh["tet_group"]] == "feed"
    side = lateral_neighbors(mesh["tet"], gap, mesh["vertices"][:, 2])
    xyz = np.vstack((probes, ring_probes())) if sizing else probes
    r = np.linalg.norm(xyz[:, :2], axis=1)
    assert np.all(r > FEED_RADIUS)
    direction = np.column_stack((-xyz[:, 1], xyz[:, 0], np.zeros_like(r))) / r[:, None]
    for point in xyz:
        scene.dgtd_domain.add(g.Rx(p1=tuple(point), outputs=["Hx", "Hy", "Hz"]))
    g.run(
        scenes=[scene], outputfile=root / "simulation", hide_progress_bars=True,
        gpu=None if gpu is None else [gpu],
    )
    with h5py.File(root / "simulation.h5") as f:
        dg = f["dgtd"]
        np.testing.assert_array_equal(mesh["tet10"], dg["tet10"][:])
        np.testing.assert_allclose(mesh["vertices"], dg["vertices"][:], atol=1e-12, rtol=1e-10)
        if promote:
            expected = gap | side if promote == "layer" else gap
            np.testing.assert_array_equal(dg["hp/orders"][:], order + expected.astype(int))
        port = f["tls/tl1"]
        time, current = port["time"][:], port["Itotal"][:]
        fields = np.array([
            [f[f"rxs/rx{i}/{component}"][:] for component in ("Hx", "Hy", "Hz")]
            for i in range(len(RADII) + 1, len(RADII) + len(xyz) + 1)
        ])
        for frequency in FREQUENCIES_GHZ:
            s = DECAY_RATE + 2j * np.pi * frequency * 1e9
            w = np.exp(-s * time)
            predicted = (fields @ w) / (current @ w)
            impedance, exact = analytical_solution(s, r)
            reference = np.array([h for _, h in exact])[:, None] * direction
            error = np.linalg.norm(predicted - reference, axis=1)
            first = slice(0, len(probes))
            row = dict(
                base_order=order, promote=promote or "none", cells=len(gap), probes=len(probes),
                r_min_mm=r[first].min() * 1000, r_max_mm=r[first].max() * 1000, frequency_GHz=frequency,
                fine_dt_fs=dg.attrs["integration_dt"] * 1e15,
                relative_norm=np.linalg.norm(error[first]) / np.linalg.norm(reference[first]),
                worst_probe=max(error[first] / np.linalg.norm(reference[first], axis=1)),
            )
            if sizing:
                ring = slice(len(probes), None)
                v = port["Vtotal"][:] @ w
                i = current @ w
                gamma = (v - Z0 * i) / (v + Z0 * i)
                stride = dg["element_time_stride"][:]
                row.update(
                    h_mm=h_mm, feed_h_mm=local_mm or h_mm,
                    gap_cells=gap.sum(), side_cells=side.sum(),
                    max_stride=stride.max(), dt_coarse_fs=stride.max() * row["fine_dt_fs"],
                    updates_per_ns=(1 / stride).sum() * 1e6 / row["fine_dt_fs"],
                    time_loop_s=dg.attrs["time_loop_seconds"],
                    ring_probes=len(error[ring]),
                    ring_norm=np.linalg.norm(error[ring]) / np.linalg.norm(reference[ring]),
                    S11_error=abs(gamma - (impedance - Z0) / (impedance + Z0)),
                )
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--sizing-study", choices=("local", "uniform", "finer", "p2", "mixed"))
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        probes = reference_probes(Path(folder))
    if args.sizing_study:
        sizes = (2.75, 2.25, 1.75, 1.25)
        if args.sizing_study == "local":
            cases = [(1, None, 3.5, h) for h in sizes]
        elif args.sizing_study == "finer":
            cases = [(1, None, 3.5, h) for h in (1.0, 0.8)]
        elif args.sizing_study == "p2":
            cases = [(2, None, 3.5, h) for h in sizes]
        elif args.sizing_study == "mixed":
            cases = [(1, mode, 3.5, None) for mode in ("gap", "layer")]
        else:
            cases = [(1, None, h, None) for h in (3.5, *sizes)] + [(2, None, 3.5, None)]
    else:
        cases = [(p, mode, 3.5, None) for p in (1, 2) for mode in (None, "gap", "layer")]
    with args.csv.open("w", newline="", encoding="utf-8") as out:
        writer = None
        for order, promote, h, local in cases:
            with TemporaryDirectory() as folder:
                for row in run(Path(folder), order, promote, args.gpu, probes, h, local, bool(args.sizing_study)):
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                out.flush()


if __name__ == "__main__":
    main()
