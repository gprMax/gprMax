"""Build and plot a cross-section of a seeded DGTD ground model.

Run python -m examples.features.subgrids.dgtd_ground --seed 42 --output ground
to create the mesh figure. A short impulse exercises field initialization.
This is a geometry demonstration with reflective outer walls.
"""

import argparse
import json
from math import inf
from pathlib import Path

import h5py

import gprMax as g


def scene(seed):
    """A 40 cm by 18 cm invariant slice with 5 to 25 percent volumetric moisture."""
    s = g.Scene()
    s.add(g.OMPThreads(2))
    s.add(g.TimeWindow(iterations=4))
    ground = g.DGTDDomain((0, 0, 0), (0.40, 0.18, inf))
    s.add(ground)
    ground.add(g.DGTDMesh(max_frequency=1.3e9, max_size=0.006, terrain_intervals=32))
    ground.add(g.DGTDSolver(field_order=1))
    ground.add(
        g.SoilPeplinski(
            sand_fraction=0.5,
            clay_fraction=0.2,
            bulk_density=1.5,
            sand_density=2.66,
            water_fraction_lower=0.05,
            water_fraction_upper=0.25,
            id="soil",
        )
    )
    ground.add(
        g.FractalBox(
            p1=(0, 0, 0),
            p2=(0.4, 0.1, inf),
            frac_dim=1.5,
            weighting=(1, 1, 1),
            n_materials=5,
            mixing_model_id="soil",
            seed=seed,
            id="ground",
        )
    )
    face = dict(p1=(0, 0.1, 0), p2=(0.4, 0.1, inf), fractal_box_id="ground")
    ground.add(
        g.AddSurfaceRoughness(
            **face, frac_dim=1.3, weighting=(1, 1), limits=(0.082, 0.118), seed=seed + 1
        )
    )
    ground.add(g.AddSurfaceWater(**face, depth=0.099))
    ground.add(g.AddGrass(**face, frac_dim=1.5, limits=(0.127, 0.152), n_blades=15, seed=seed + 2))
    s.add(g.Waveform(wave_type="impulse", amp=1, freq=1e9, id="pulse"))
    s.add(g.HertzianDipole(p1=(0.20, 0.16, inf), polarisation="z", waveform_id="pulse"))
    return s


def plot(path):
    """Draw actual triangular cell assignments from the DGTD output file."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    with h5py.File(path.with_suffix(".h5")) as h5:
        mesh = h5["dgtd"]
        triangles = mesh["vertices"][:, :2][mesh["tri"][:]] * 100
        names = mesh["tri_names"].asstr()[:][mesh["tri_group"][:]]
        box = next(
            p for kind, p in json.loads(mesh.attrs["cad_model"])["solids"] if kind == "FractalBox"
        )
    bins = box["bins"]
    colors = dict(zip(bins, ["#f6d9a5", "#d7ab71", "#b88049", "#8b542d", "#593520"]))
    colors.update(free_space="#edf6fa", water="#309ed1", grass="#3f851b")
    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.subplots_adjust(top=0.82, bottom=0.20, left=0.085, right=0.97)
    fig.text(
        0.085, 0.922, "A slice through simulated ground", weight="bold", size=20, color="#1a303b"
    )
    fig.text(
        0.085,
        0.864,
        f"DGTD  /  {len(names):,} fitted triangles  /  soil seed {box['seed']}"
        "  /  water level 9.9 cm",
        size=12,
        color="#436176",
    )
    ax.add_collection(
        PolyCollection(
            triangles,
            facecolors=[colors[n] for n in names],
            edgecolors=(0.12, 0.18, 0.23, 0.25),
            linewidths=0.25,
            antialiased=False,
        )
    )
    ax.set(xlim=(0, 40), ylim=(0, 18), xlabel="Horizontal distance (cm)", ylabel="Height (cm)")
    ax.set_aspect("equal")
    ax.spines[:].set_color("#7c929d")
    handles = [Patch(color=colors[b], label=f"{7 + 4 * i}%") for i, b in enumerate(bins)]
    handles.extend(Patch(color=colors[k], label=k.capitalize()) for k in ("water", "grass"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=7,
        frameon=False,
        title="Soil water content by volume                              Surface materials",
    )
    fig.savefig(path.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("ground"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    g.run(scenes=[scene(args.seed)], outputfile=args.output, hide_progress_bars=True, log_level=40)
    plot(args.output)
