"""Compare the PEC sweep to absolute bistatic Mie RCS."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Circle
from .plot import case_label, plot
from testing.validation.mie_pec import pec_sphere_bistatic_rcs
import matplotlib.pyplot as plt
from testing.dgtd.pec_sphere.sampling import (
    ANGLE,
    FREQ,
    RADIUS,
    db,
    read_rcs,
    relative_error,
    rms,
    solve_time,
    write,
)


def save(fig, dest, name):
    fig.savefig(dest / (name + ".png"), dpi=155, facecolor="white")
    plt.close(fig)


def draw_mesh_section(ax, xyz, tetrahedra):
    # Offset slightly from the midplane to avoid coincident tetrahedron faces.
    plane = 0.02
    xyz = xyz[tetrahedra]
    z = xyz[:, :, 2]
    crossing = xyz[(z.min(axis=1) < plane) & (z.max(axis=1) > plane)]
    segments = []
    for tet in crossing:
        polygon = []
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            if (tet[a, 2] < plane) != (tet[b, 2] < plane):
                w = (plane - tet[a, 2]) / (tet[b, 2] - tet[a, 2])
                polygon.append(tet[a, :2] + w * (tet[b, :2] - tet[a, :2]))
        polygon = np.asarray(polygon)
        delta = polygon - polygon.mean(axis=0)
        polygon = polygon[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
        segments.append(np.vstack([polygon, polygon[0]]))
    ax.add_collection(LineCollection(segments, linewidths=0.29, colors="#346675"))
    ax.set(xlim=(-45, 45), ylim=(-45, 45), aspect="equal", xlabel="x (mm)")


def analyze(folder, output=None):
    output = output or folder
    cases = {}
    for prefix in ("fdtd90_", "dg_"):
        for path in folder.glob(prefix + "*mm.json"):
            info = solve_time(folder, path.stem)
            size = info["size_mm"]
            family = f"dg_p{info['order']}" if info["solver"] == "dg" else "fdtd90"
            tag = f"{family}_{size:g}mm".replace(".", "p")
            if tag in cases:
                raise ValueError(f"Duplicate result for {tag} in {folder}")
            cases[tag] = (family, path.with_suffix(".h5"), info)
    if not cases:
        raise ValueError(f"No completed sphere runs in {folder}")
    tags = sorted(cases, key=lambda tag: (
        cases[tag][0] != "fdtd90", cases[tag][0], -cases[tag][2]["size_mm"]))
    fdtd = [tag for tag in tags if cases[tag][0] == "fdtd90"]
    # Field order does not change a tetrahedral mesh. Draw each mesh once.
    dg_meshes = {}
    for tag in tags:
        if tag not in fdtd:
            dg_meshes.setdefault(cases[tag][2]["mesh_hash"], tag)
    dgtd = list(dg_meshes.values())
    groups = (fdtd, dgtd)
    reference = np.array(
        [
            [
                pec_sphere_bistatic_rcs(f, RADIUS, np.deg2rad(ANGLE), polarisation=p)
                for p in ("perpendicular", "parallel")
            ]
            for f in FREQ
        ]
    )
    summary, patterns = [], []
    columns = max(map(len, groups))
    rows = sum(bool(group) for group in groups)
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(3 * columns, 3.1 * rows), layout="constrained")
    mesh_axes = {}
    for axes_row, group in zip(axes, filter(None, groups)):
        mesh_axes.update(zip(group, axes_row))
        for empty in axes_row[len(group) :]:
            empty.remove()
    if dgtd:
        section_fig, sections = plt.subplots(
            1, len(dgtd), squeeze=False, figsize=(4 * len(dgtd), 4.4), layout="constrained"
        )
    rcs = {}
    mesh_metrics = {}
    for tag in tags:
        family, path, info = cases[tag]
        draw_mesh = tag in mesh_axes
        if draw_mesh:
            ax = mesh_axes[tag]
        size = info["size_mm"]
        surface_h = facets = ""
        label = case_label(family, size)
        with h5py.File(path) as h:
            data = read_rcs(h)
            if tag in fdtd:
                count = round(90 / size) ** 3
                edges = np.arange(-np.ceil(19 / size), np.ceil(19 / size) + 1) * size
                xy = (edges[1:] + edges[:-1]) / 2
                occupied = xy[:, None] ** 2 + xy**2 + (size / 2) ** 2 <= 16**2
                ax.pcolormesh(
                    edges, edges, occupied, cmap="Blues", edgecolors="#c8d6de", linewidth=0.18, shading="flat"
                )
            else:
                mesh = h["dgtd"]
                count = info["tetrahedra"]
                mesh_hash = mesh.attrs["mesh_sha256"]
                assert mesh_hash == info["mesh_hash"] and mesh.attrs["order"] == info["order"]
                assert set(mesh["tet_names"].asstr()[:]) == {"free_space"}
                if draw_mesh:
                    xyz = (mesh["vertices"][:] - 0.081) * 1000
                    tri = mesh["tri"][:]
                    on_sphere = np.all(np.isclose(np.linalg.norm(xyz[tri], axis=2), 16, atol=1e-7), axis=1)
                    sphere = xyz[tri[on_sphere]]
                    facets = len(sphere)
                    edge_ids = np.concatenate([tri[on_sphere][:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
                    unique, multiplicity = np.unique(np.sort(edge_ids, axis=1), axis=0, return_counts=True)
                    assert len(unique) and (multiplicity == 2).all()
                    surface_h = np.median(np.linalg.norm(xyz[unique[:, 0]] - xyz[unique[:, 1]], axis=1))
                    front = sphere[sphere[:, :, 2].mean(axis=1) >= 0]
                    ax.add_collection(
                        PolyCollection(front[:, :, :2], facecolor="#d8ebf0", edgecolor="#276076", linewidth=0.45)
                    )
                    section = sections[0, dgtd.index(tag)]
                    draw_mesh_section(section, xyz, mesh["tet"][:])
                    section.set_title(f"{size:g} mm cap\n{count:,} tetrahedra")
                    mesh_metrics[mesh_hash] = facets, surface_h
                else:
                    facets, surface_h = mesh_metrics[mesh_hash]
            assert np.isfinite(data).all() and np.all(data >= 0)
            steps = int(h.attrs["Iterations"])
        rcs[tag] = data
        err = 100 * relative_error(data, reference)
        back = db(data[:, 0, -1]) - db(reference[:, 0, -1])
        summary.append(
            [label, count, steps, facets, surface_h, rms(err), rms(back), info["solve_seconds"], info["wall_seconds"]]
        )
        if draw_mesh:
            ax.add_patch(Circle((0, 0), 16, fill=False, ls="--", lw=0.8, color="#323232"))
            ax.set(xlim=(-18, 18), ylim=(-18, 18), aspect="equal", title=label if tag in fdtd else f"DGTD ({size:g} mm cap)", xlabel="x (mm)")
            if ax.get_subplotspec().is_first_col():
                ax.set_ylabel("y (mm)")
    fig.suptitle("PEC sphere · central voxel slice and surface triangulation")
    save(fig, output, "meshes")
    if dgtd:
        sections[0, 0].set_ylabel("y (mm)")
        section_fig.suptitle("DGTD volume meshes through the PEC sphere · coordinates relative to centre")
        save(section_fig, output, "volume_meshes")
    write(
        output,
        "comparison",
        [
            "case",
            "cells_or_tets",
            "samples",
            "PEC_facets",
            "median_PEC_edge_mm",
            "band_RMS_relative_cut_RCS_percent",
            "backscatter_RMS_dB",
            "solve_s",
            "wall_s",
        ],
        summary,
    )
    for j, f in enumerate(FREQ):
        for plane, name in enumerate(("H-plane", "E-plane")):
            for k, angle in enumerate(ANGLE):
                patterns.append(
                    [f / 1e9, name, angle, reference[j, plane, k], *(rcs[tag][j, plane, k] for tag in tags)]
                )
    write(output, "absolute_rcs", ["GHz", "plane", "angle_deg", "Mie_m2", *(t + "_m2" for t in tags)], patterns)
    plot(output, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
