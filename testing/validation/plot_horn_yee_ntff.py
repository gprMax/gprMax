"""Plot and verify the Yee sampling surface against the hybrid mesh written by the solver."""
import argparse
from itertools import combinations
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from gprMax.ntff.surfaces import build_all_component_surfaces, COMPONENT_OFFSETS


def plot(path):
    with h5py.File(path) as f:
        mesh = f["dgtd"]
        vertices = mesh["vertices"][:] * 1000
        tet = mesh["tet"][:]
        tri = mesh["tri"][:]
        tags = mesh["tri_names"].asstr()[:][mesh["tri_group"][:]]
        counts = f.attrs["nx_ny_nz"]
        spacing = f.attrs["dx_dy_dz"]
        bounds = f["ntff/surface"].attrs["logical_bounds"].reshape(2, 3)
        assert f["ntff/surface"].attrs["closure_exact"]
        assert f["ntff/surface/frequency/band"].attrs["formulation"] == "ksir"
    lo, hi = vertices.min(0), vertices.max(0)
    surfaces = build_all_component_surfaces(*bounds, spacing, counts + 1)
    for comp, surface in surfaces.items():
        for face in surface.faces:
            for indices in (face.inside_indices, face.outside_indices):
                xyz = (indices + COMPONENT_OFFSETS[comp]) * spacing * 1000
                a = face.normal_axis
                assert np.all(xyz[:, a] < lo[a] if face.normal_sign < 0 else xyz[:, a] > hi[a])
                assert np.all(xyz > 10) and np.all(xyz < counts * spacing * 1000 - 10)
    fig = plt.figure(figsize=(11, 5.5), layout="constrained")
    ax = fig.add_subplot(121)
    dx = spacing[0] * 1000
    extent = counts[0] * dx
    ax.add_patch(Rectangle((0, 0), extent, extent, color="#ece6d9"))
    ax.add_patch(Rectangle((10, 10), extent-20, extent-20, color="#f3f8fb"))
    for t in np.arange(0, extent+dx/2, dx):
        ax.axvline(t, lw=.36, color="#a5b5bd")
        ax.axhline(t, lw=.36, color="#a5b5bd")
    # Intersection polygons of the actual tetrahedra with a near-centre y plane.
    y = 64.001
    polys = []
    for cell in vertices[tet]:
        d = cell[:, 1] - y
        if d.min() >= 0 or d.max() <= 0:
            continue
        points = []
        for i, j in combinations(range(4), 2):
            if d[i] * d[j] < 0:
                points.append((cell[i] + d[i]/(d[i]-d[j])*(cell[j]-cell[i]))[[0,2]])
        points = np.asarray(points)
        offset = points-points.mean(0)
        polys.append(points[np.argsort(np.arctan2(offset[:,1], offset[:,0]))])
    ax.add_collection(PolyCollection(polys, facecolors="white", edgecolors="#819cac", linewidths=.37, zorder=3))
    for raw, color, ls in ((np.array([lo, hi]),"#284e60","-"),(bounds*spacing*1000,"#d34820","--")):
        a,b = raw[:,[0,2]]
        ax.add_patch(Rectangle(a,*(b-a),fill=False,edgecolor=color,lw=1.8,ls=ls,zorder=5))
    lines = []
    for pts in vertices[tri[np.isin(tags, ["pec", "feed"])]]:
        points = []
        for i,j in combinations(range(3),2):
            di,dj = pts[i,1]-y,pts[j,1]-y
            if di*dj < 0:
                points.append((pts[i]+di/(di-dj)*(pts[j]-pts[i]))[[0,2]])
        if len(points)==2:
            lines.append(points)
    ax.add_collection(LineCollection(lines,colors="#142e40",linewidths=2.2,zorder=5))
    ax.set(xlim=(0,extent),ylim=(0,extent),aspect="equal",xlabel="x (mm)",ylabel="z (mm)",
           title="Yee lattice and tetrahedral section")
    ax.legend(handles=[Line2D([],[],color="#d34820",ls="--",label="Exterior Ramahi surface"),
                       Line2D([],[],color="#284e60",label="Yee–DG interface"),
                       Rectangle((0,0),1,1,fc="#ece6d9",label="10 mm PML")],
              loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,fontsize=8,frameon=False)
    horn = fig.add_subplot(122,projection="3d")
    for tag,color in (("pec","#adcbd5"),("feed","#e69a64")):
        horn.add_collection3d(Poly3DCollection(vertices[tri[tags==tag]], facecolors=color,
                              edgecolors="#375667",linewidths=.45))
    horn.set(xlim=(42,86),ylim=(47,81),zlim=(42,88),xlabel="x (mm)",ylabel="y (mm)",zlabel="z (mm)",
             title="Conformal horn wall mesh")
    horn.set_box_aspect((44,34,46))
    horn.view_init(33,-56)
    fig.savefig(path.with_name("hybrid_mesh.png"),dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    plot(parser.parse_args().file)
