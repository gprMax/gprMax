"""Apply fixed local size targets to the P1 square-feed dipole in the CST study.

The original 4 mm P1 solution defines the 40 target centres. The instrumented
mesh reader isolates a prescribed sizing experiment from automatic marking.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from scipy.constants import c

import gprMax as g
from gprMax.dgtd import standalone
from gprMax.toolboxes.cst import build_scene, read_project
from gprMax.toolboxes.cst.terminals import terminal_column
from testing.validation.feed_polynomial import lateral_neighbors


def check(path, width):
    with h5py.File(path) as f:
        mesh = f["dgtd"]
        tet = mesh["tet"][:]
        vertices = mesh["vertices"][:]
        gap = mesh["tet_names"].asstr()[:][mesh["tet_group"][:]] == "cst_gap_1"
        layer = lateral_neighbors(tet, gap, vertices[:, 2])
        xyz = vertices[tet[gap]]
        volume = abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])).sum() / 6
        np.testing.assert_allclose(np.ptp(xyz, axis=(0, 1)), [width, width, 0.004], rtol=1e-10)
        np.testing.assert_allclose(volume, width**2 * 0.004, rtol=1e-10)
        assert (mesh["element_time_stride"][:][gap] == 1).all()
        assert mesh.attrs["order"] == mesh.attrs["geometry_order"] == 1
        assert mesh.attrs["time_integrator"] == "lts-ab3"
        np.testing.assert_allclose(f["tls/tl1/time"][-1], 3.25e-9, rtol=1e-10)
        print(f"Tetrahedra {len(tet)}, gap {gap.sum()}, first layer {layer.sum()}")
        return vertices[tet[gap | layer]].mean(axis=1), mesh.attrs["cad_model"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("baseline", type=Path, help="Uniform P1 simulation.h5 with the 3.137 mm² square")
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-mm", type=float, required=True)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if not 0 < args.target_mm < 4:
        parser.error("The local size must be positive and smaller than the 4 mm background")
    model = read_project(args.project)
    width = c / (100 * model.band[1]) * np.sqrt(np.pi)
    scene = build_scene(
        model, points=5, pml=0.012, max_size=0.004, order=1, duration=3.25e-9,
        energy_db=None, feed_widths={1: width}, feed_refinement=False,
    )
    centers, original_cad = check(args.baseline, width)
    targets = np.column_stack((centers, np.full(len(centers), args.target_mm * 1e-3)))
    read_mesh = standalone.read_mesh

    def marked(*a, **kwargs):
        assert kwargs.get("targets") is None
        kwargs["targets"] = targets
        return read_mesh(*a, **kwargs)

    args.output.mkdir(parents=True)
    with patch.object(standalone, "read_mesh", marked):
        g.run(
            scenes=[scene], outputfile=args.output / "simulation",
            gpu=None if args.gpu is None else [args.gpu], hide_progress_bars=True,
        )
    _, cad = check(args.output / "simulation.h5", width)
    np.testing.assert_equal(cad, original_cad)
    terminal_column(args.output, model, [1], 5)


if __name__ == "__main__":
    main()
