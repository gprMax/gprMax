"""Compare the PEC sweep to absolute bistatic Mie RCS."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Circle
from testing.validation.mie_pec import pec_sphere_bistatic_rcs
from testing.validation.plot_sphere_farfield_study import (
    ANGLE, FREQ, RADIUS, db, domain_rcs, incident_power, plt, read_fields,
    relative_error, rms, save, sigma, solve_time, write,
)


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
    ax.add_collection(LineCollection(segments, linewidths=.29, colors="#346675"))
    ax.set(xlim=(-45,45), ylim=(-45,45), aspect="equal", xlabel="x (mm)")


def analyze(folder):
    tags = ("fdtd90_1p5mm", "fdtd90_1mm", "fdtd90_0p75mm", "dg_8mm", "dg_6mm", "dg_4mm")
    colors = ("#c08564", "#d66426", "#973809", "#77a4c1", "#3487a7", "#004f75")
    reference = np.array([[pec_sphere_bistatic_rcs(f, RADIUS, np.deg2rad(ANGLE), polarisation=p)
                           for p in ("perpendicular", "parallel")] for f in FREQ])
    summary, spectra, patterns, box_sizes = [], [], [], []
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), layout="constrained")
    section_fig, sections = plt.subplots(1, 3, figsize=(12, 4.4), layout="constrained")
    rcs = {}
    labels = {}
    for i, tag in enumerate(tags):
        info = solve_time(folder, tag)
        ax = axes.flat[i]
        size = info["size_mm"]
        surface_h = facets = ""
        with h5py.File(folder / (tag + ".h5")) as h:
            if i < 3:
                label = f"Yee {size:g} mm"
                data = sigma(read_fields(h), incident_power(h))
                stored = h["ntff/box/frequency/band/far_field/cuts/fields/rcs"][:]
                np.testing.assert_allclose(data.reshape(stored.shape), stored, rtol=1e-10, atol=1e-16)
                count = round(90 / size)**3
                edges = np.arange(-np.ceil(19/size), np.ceil(19/size)+1)*size
                xy = (edges[1:] + edges[:-1])/2
                occupied = xy[:, None]**2 + xy**2 + (size/2)**2 <= 16**2
                ax.pcolormesh(edges, edges, occupied, cmap="Blues", edgecolors="#c8d6de", linewidth=.18, shading="flat")
            else:
                label = f"P2 cap {size:g} mm"
                data = domain_rcs(h)
                mesh = h["dgtd"]
                assert int(mesh.attrs["order"]) == 2 and set(mesh["tet_names"].asstr()[:]) == {"free_space"}
                xyz = (mesh["vertices"][:]-0.081)*1000
                tri = mesh["tri"][:]
                on_sphere = np.all(np.isclose(np.linalg.norm(xyz[tri], axis=2), 16, atol=1e-7), axis=1)
                sphere = xyz[tri[on_sphere]]
                facets = len(sphere)
                edge_ids = np.concatenate([tri[on_sphere][:, [a, b]] for a,b in ((0,1),(1,2),(2,0))])
                unique, multiplicity = np.unique(np.sort(edge_ids, axis=1), axis=0, return_counts=True)
                assert len(unique) and (multiplicity == 2).all()
                surface_h = np.median(np.linalg.norm(xyz[unique[:, 0]] - xyz[unique[:, 1]], axis=1))
                front = sphere[sphere[:, :, 2].mean(axis=1) >= 0]
                ax.add_collection(PolyCollection(front[:, :, :2], facecolor="#d8ebf0", edgecolor="#276076", linewidth=.45))
                count = info["tetrahedra"]
                draw_mesh_section(sections[i-3], xyz, mesh["tet"][:])
                sections[i-3].set_title(f"{label} · {count:,} tetrahedra")
            assert np.isfinite(data).all() and np.all(data >= 0)
            steps = int(h.attrs["Iterations"])
        rcs[tag], labels[tag] = data, label
        err = 100*relative_error(data, reference)
        back = db(data[:, 0, -1])-db(reference[:, 0, -1])
        summary.append([label, count, steps, facets, surface_h, rms(err), rms(back), info["solve_seconds"], info["wall_seconds"]])
        if i < 3:
            large_tag = tag.replace("fdtd90", "fdtd")
            with h5py.File(folder / (large_tag + ".h5")) as large:
                control = sigma(read_fields(large), incident_power(large))
            box_sizes.append([size, rms(err), 100*rms(relative_error(control, reference)),
                              100*rms(relative_error(data, control)), info["solve_seconds"],
                              solve_time(folder, large_tag)["solve_seconds"]])
        spectra.extend(zip([label]*len(FREQ), FREQ/1e9, err, back))
        ax.add_patch(Circle((0,0),16,fill=False,ls="--",lw=.8,color="#323232"))
        ax.set(xlim=(-18,18), ylim=(-18,18), aspect="equal", title=label, xlabel="x (mm)")
        if i%3 == 0:
            ax.set_ylabel("y (mm)")
    fig.suptitle("PEC sphere · Yee central voxel slice and DG surface triangulation")
    save(fig, folder, "meshes")
    sections[0].set_ylabel("y (mm)")
    section_fig.suptitle("P2 volume meshes through the PEC sphere · coordinates relative to centre")
    save(section_fig, folder, "volume_meshes")
    write(folder,"comparison",["case","cells_or_tets","samples","PEC_facets","median_PEC_edge_mm","band_RMS_relative_cut_RCS_percent","backscatter_RMS_dB","solve_s","wall_s"],summary)
    write(folder,"errors_by_frequency",["case","GHz","relative_cut_RCS_percent","backscatter_error_dB"],spectra)
    write(folder,"fdtd_box_control",["spacing_mm","90mm_error_percent","162mm_error_percent",
                                     "relative_RCS_difference_percent","90mm_solve_s","162mm_solve_s"],box_sizes)
    fig, axes = plt.subplots(len(FREQ),2,figsize=(11,16),sharex=True,sharey="row",layout="constrained")
    for j,f in enumerate(FREQ):
        for plane,name in enumerate(("H-plane","E-plane")):
            ax=axes[j,plane]
            ax.plot(ANGLE, db(reference[j,plane]), color="black", lw=1.7, label="PEC Mie")
            for i,tag in enumerate(tags):
                ax.plot(ANGLE,db(rcs[tag][j,plane]),color=colors[i],ls="--" if i<3 else "-",lw=1,label=labels[tag])
            for k,angle in enumerate(ANGLE):
                patterns.append([f/1e9,name,angle,reference[j,plane,k],*(rcs[tag][j,plane,k] for tag in tags)])
            ax.grid(alpha=.2)
            ax.set_title(f"{f/1e9:g} GHz · {name}")
            if not plane:
                ax.set_ylabel("RCS (dBsm)")
            if j == len(FREQ)-1:
                ax.set_xlabel("Scattering angle (degrees)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside upper center",ncol=4)
    save(fig,folder,"angular_rcs")
    write(folder,"absolute_rcs",["GHz","plane","angle_deg","Mie_m2",*(t+"_m2" for t in tags)],patterns)
    fig, axes = plt.subplots(1,3,figsize=(14,4.8),layout="constrained")
    axes[0].plot(FREQ/1e9, db(reference[:,0,-1]), "k-", label="PEC Mie")
    for i,tag in enumerate(tags):
        val = rcs[tag]
        style=dict(color=colors[i],marker="o" if i<3 else "s",ms=3,ls="--" if i<3 else "-",label=labels[tag])
        axes[0].plot(FREQ/1e9,db(val[:,0,-1]),**style)
        axes[1].plot(FREQ/1e9,100*relative_error(val,reference),**style)
        axes[2].scatter(summary[i][-2],summary[i][5],color=colors[i],marker=style["marker"])
        axes[2].annotate(labels[tag].split(" ",1)[1].removeprefix("cap "),(summary[i][-2],summary[i][5]),xytext=(3,5),textcoords="offset points",fontsize=8)
    axes[0].set(xlabel="Frequency (GHz)",ylabel="Monostatic RCS (dBsm)")
    axes[1].set(xlabel="Frequency (GHz)",ylabel="Relative angular RCS error (%)")
    axes[2].set(xlabel="CUDA solve time (s)",ylabel="Band RMS angular RCS error (%)",xscale="log")
    axes[2].margins(.22)
    for ax in axes: ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncol=4)
    save(fig,folder,"accuracy_and_time")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    analyze(parser.parse_args().folder)
