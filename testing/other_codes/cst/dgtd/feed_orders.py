"""Compare uniform and local polynomial orders for the same CST dipole mesh."""

import argparse
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import c

import gprMax as g
from gprMax.toolboxes.cst import build_scene, read_project
from gprMax.toolboxes.cst.terminals import terminal_column
from testing.validation.feed_polynomial import lateral_neighbors


def run(project, mesh_file, output, layers, gpu, shape, base_order, max_size_mm):
    model = read_project(project)
    with h5py.File(mesh_file) as f:
        mesh = f["dgtd"]
        tet = mesh["tet"][:]
        vertices = mesh["vertices"][:]
        xyz = vertices[tet]
        gap = mesh["tet_names"].asstr()[:][mesh["tet_group"][:]] == "cst_gap_1"
    if not gap.any():
        raise ValueError("Use the P2 dipole solution with a gap on discrete port 1")
    exterior = lateral_neighbors(tet, gap, vertices[:, 2])
    high = gap | exterior if layers else gap
    ceiling = base_order + (layers >= 0)

    def orders(centers):
        # Mesh generation and ordering can differ across Gmsh builds.
        np.testing.assert_allclose(centers, xyz.mean(axis=1), rtol=1e-10, atol=1e-12)
        return np.where(high, ceiling, base_order)

    area_factor = np.pi if shape == "nominal" else 8 * np.sin(np.pi / 8)
    width = c / (100 * model.band[1]) * np.sqrt(area_factor)
    scene = build_scene(
        model, points=5, pml=0.012, max_size=max_size_mm * 1e-3, order=ceiling,
        duration=3.25e-9, energy_db=None, feed_refinement=False,
        feed_cylinder_radii={1: 0.0015} if shape == "round" else None,
        feed_widths=None if shape == "round" else {1: width},
    )
    domain = scene.dgtd_domain
    if layers >= 0:
        domain.solver = replace(
            domain.solver, hp_refinement=g.DGTDHPRefinement(orders=orders, min_order=base_order)
        )
    output.mkdir(parents=True)
    g.run(
        scenes=[scene], outputfile=output / "simulation",
        gpu=None if gpu is None else [gpu], hide_progress_bars=True,
    )
    with h5py.File(output / "simulation.h5") as f:
        mesh = f["dgtd"]
        np.testing.assert_array_equal(tet, mesh["tet"][:])
        np.testing.assert_allclose(xyz, mesh["vertices"][:][tet], rtol=1e-10, atol=1e-12)
        if layers >= 0:
            hp = mesh["hp"]
            expected = np.where(high | hp["protected"][:].astype(bool), ceiling, base_order)
            np.testing.assert_array_equal(hp["orders"][:], expected)
            print(f"Gap cells {gap.sum()}, exterior cells {exterior.sum()}, P{ceiling} cells {(expected == ceiling).sum()}")
            print(f"Active field DOFs {hp.attrs['active_dofs']}")
    terminal_column(output, model, [1], 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("mesh_file", type=Path, help="P2 simulation.h5 from the same dipole")
    parser.add_argument("output", type=Path, help="New directory for this run")
    parser.add_argument("--layers", type=int, choices=(-1, 0, 1), required=True,
                        help="-1 uniform, 0 protected cells, 1 also raise the side neighbours")
    parser.add_argument("--base-order", type=int, choices=(1, 2), default=2)
    parser.add_argument("--max-size-mm", type=float, default=6.0)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--shape", choices=("round", "square", "nominal"), default="round",
                        help="1.5 mm radius, 3.057 mm² square or 3.137 mm² square")
    args = parser.parse_args()
    run(args.project, args.mesh_file, args.output, args.layers, args.gpu, args.shape, args.base_order, args.max_size_mm)


if __name__ == "__main__":
    main()
