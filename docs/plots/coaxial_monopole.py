"""Reproduce the physical mesh sections and native-port refinement table.

From the repository root, run the standalone monopole and its one-pass
refinement as in DGTD.rst. Run the straight through-line with
python -m examples.dgtd.coaxial_monopole.run_dgtd --through
then call python -m docs.plots.coaxial_monopole. Supply --through for CUDA.
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from examples.dgtd.coaxial_monopole.monopole import PORT_Z_MM, point
from examples.dgtd.coaxial_monopole.spectra import BAND, db, load
from testing.dgtd.pec_sphere.extract import draw_mesh_section


def draw(ax, path, title, planes):
    with h5py.File(path) as h:
        mesh = h["dgtd"]
        xyz = 1000 * (mesh["vertices"][:] - point(0, 0, 0))
        # Auxiliary guide coordinates can overlap the physical mesh.
        tets = mesh["tet"][: mesh.attrs["physical_tetrahedra"]]
    # Slice parallel to xz, 0.02 mm off axis to avoid coincident faces.
    draw_mesh_section(ax, xyz[:, [0, 2, 1]], tets)
    for z in planes:
        ax.hlines([z, z], (-4.6, 2), (-2, 4.6), linewidth=2.8, color="#c85110")
    ax.set(aspect="equal", title=title, ylabel="z (mm)")
    extent = xyz[tets.ravel()].max(axis=0)
    ax.set_xlim(-extent[0] - 1, extent[0] + 1)
    ax.set_ylim(-extent[2] - 1, extent[2] + 1)


def compare(baseline, refined, output):
    (before,), _, meta, _ = load(baseline)
    (after,), _, _, _ = load(refined)
    with h5py.File(refined) as h:
        refinement = h["dgtd/mesh_refinement"]
        if refinement.attrs["base_mesh_sha256"] != meta["mesh_hash"]:
            raise ValueError("The initial mesh differs from the baseline")
        if not refinement["pass_1"].attrs["accepted"]:
            raise ValueError("The pilot kept the baseline mesh")
    rows = np.column_stack(
        [BAND, before.real, before.imag, after.real, after.imag, db(before), db(after), db(after) - db(before)]
    )
    np.savetxt(
        output,
        rows,
        delimiter=",",
        fmt="%.15g",
        comments="",
        header=(
            "frequency_Hz,baseline_S11_re,baseline_S11_im,refined_S11_re,refined_S11_im,"
            "baseline_S11_dB,refined_S11_dB,refined_minus_baseline_dB"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=Path, default=Path("runs/coaxial_monopole/through_cpu.h5"))
    parser.add_argument("--baseline", type=Path, default=Path("monopole.h5"))
    parser.add_argument("--refined", type=Path, default=Path("monopole_refined.h5"))
    parser.add_argument("--output", type=Path, default=Path("figures/coaxial_monopole"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    compare(args.baseline, args.refined, args.output / "monopole_refinement.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2), width_ratios=(2, 3), layout="constrained")
    draw(axes[0], args.through, "Coax through-line", (PORT_Z_MM, -PORT_Z_MM))
    draw(axes[1], args.baseline, "Finite-ground monopole", (PORT_Z_MM,))
    fig.savefig(args.output / "dgtd_coax_monopole_mesh.png", dpi=175, facecolor="white")
    plt.close(fig)
