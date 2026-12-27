"""Show where the horn sits in the Yee grid and how the DG mesh resolves its walls."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle


def plot(path, output):
    with h5py.File(path, "r") as result:
        mesh = result["VTKHDF"]
        fields = mesh["FieldData"]
        if "yee_grid_size" not in fields:
            raise ValueError("Choose the .dgtd.vtkhdf preview generated with --hybrid")
        step = fields["yee_grid_spacing"][:] * 1000
        size = fields["yee_grid_size"][:] * step
        lo = fields["yee_subgrid_lower"][:] * step
        hi = fields["yee_subgrid_upper"][:] * step
        groups = dict(zip(fields["geometry_tag_names"].asstr()[:], fields["geometry_tag_ids"][:]))
        tags = mesh["CellData/TagID"][:]
        # The first three nodes of each triangular surface cell are the corners.
        # All faces in this CAD model are planar.
        starts = mesh["Offsets"][:-1][tags == groups["pec"]]
        corners = mesh["Connectivity"][:][starts[:, None] + np.arange(3)]
        walls = mesh["Points"][:][corners] * 1000

    # Project the wall facing -y onto xz. The opposite wall would obscure the edges.
    front = walls[walls[:, :, 1].max(axis=1) < size[1] / 2]
    triangles = front[:, :, [0, 2]]
    fig, (domain, horn) = plt.subplots(1, 2, figsize=(9, 4.8), layout="constrained")
    domain.set(title="Coupled domain", xlim=(0, size[0]), ylim=(0, size[2]))
    domain.set_xticks(np.arange(size[0] / step[0] + 1) * step[0], minor=True)
    domain.set_yticks(np.arange(size[2] / step[2] + 1) * step[2], minor=True)
    domain.grid(which="both", lw=0.35, color="#c1cdd7")
    domain.tick_params(which="minor", length=0)
    domain.set_axisbelow(True)
    domain.add_patch(Rectangle(lo[[0, 2]], hi[0] - lo[0], hi[2] - lo[2],
                               facecolor="#e2f2ef", edgecolor="#007972", lw=1.5))
    domain.text(size[0] / 2, hi[2] - 9, "DGTD region", ha="center", color="#00544f")
    domain.text(size[0] / 2, 7, "Yee grid", ha="center", backgroundcolor="white")
    horn.set_title("Horn wall facing −y")
    for ax in (domain, horn):
        ax.add_collection(PolyCollection(triangles, facecolor="#abd6ce", edgecolor="#144954", lw=0.7))
        ax.set(aspect="equal", xlabel="x (mm)", ylabel="z (mm)")
    horn.autoscale_view()
    horn.margins(0.15)
    for z, label, dy in ((triangles[:, :, 1].min(), "Feed", -2.5),
                         (triangles[:, :, 1].max(), "Aperture", 2.5)):
        edge = triangles[:, :, 0][np.isclose(triangles[:, :, 1], z)]
        horn.plot([edge.min(), edge.max()], [z, z], lw=2.5, color="#bd4a15")
        horn.text((edge.min() + edge.max()) / 2, z + dy, label, ha="center", va="center", color="#963a11")
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Coupled .dgtd.vtkhdf geometry preview")
    parser.add_argument("--output", type=Path, default=Path("figures/subgrid_horn/mesh.png"))
    args = parser.parse_args()
    plot(args.mesh, args.output)
