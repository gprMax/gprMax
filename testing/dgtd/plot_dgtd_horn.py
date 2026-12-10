"""Plot the tetrahedra, one-port reflection and closed-surface radiation from DG horn HDF5 runs."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def read_run(path):
    with h5py.File(path, "r") as f:
        dg = f["dgtd"]
        data = f if "eigenmode_ports" in f else dg
        port = data["eigenmode_ports/port1"]
        far = data["ntff/surface/frequency/band/far_field/pattern"]
        s, mask, freq = port["S11"][:], port["valid_S11"][:], port["frequency"][:]
        i = np.flatnonzero(np.isclose(freq, 10e9)).item()
        if not (mask.all() and port["power_wave_valid"][:].all() and np.isfinite(s).all()):
            raise ValueError(f"Invalid or unexcited TE10 bins in {path}")
        bands = data["ntff/surface/frequency/band/frequencies"][:]
        ff_index = np.flatnonzero(np.isclose(bands, 10e9)).item()
        intensity = far["fields/directivity_dbi"][ff_index]
        inc, out = abs(port["incident"][0, i]) ** 2, abs(port["outgoing"][0, i]) ** 2
        accepted = inc - out
        radiated = far["radiated_power"][ff_index]
        if not (np.isfinite(intensity).all() and 0 < accepted <= inc and radiated > 0):
            raise ValueError(f"Invalid antenna spectrum in {path}")
        theta, phi = far["theta"][:], far["phi"][:]
        ibore = np.flatnonzero(theta == 0)[0]
        peak = np.argmax(intensity)
        dg_info = dict(
            backend=str(dg.attrs["backend"]),
            mesh_sha256=dg.attrs["mesh_sha256"],
            tetrahedra=int(dg.attrs["tetrahedra"]),
            order=int(dg.attrs["order"]),
            preset=json.loads(dg.attrs["mesh_sizing"])["preset"],
            field_dt_s=float(dg.attrs["dt"]),
            samples=len(port["time"]),
            time_window_s=float(port["time"][-1]),
            valid_s11_bins=int(mask.sum()),
            s11_db_10GHz=float(20 * np.log10(abs(s[i]))),
            peak_directivity_dbi=float(intensity[peak]),
            peak_theta_deg=float(theta[peak]),
            boresight_realized_gain_dbi=float(intensity[ibore] + 10 * np.log10(radiated / inc)),
            incident_spectral_power=float(inc),
            accepted_spectral_power=float(accepted),
            radiated_spectral_power=float(radiated),
            radiated_to_accepted=float(radiated / accepted),
        )
        if "time_loop_seconds" in dg.attrs:
            dg_info["time_loop_seconds"] = float(dg.attrs["time_loop_seconds"])
        return dict(path=path.name, info=dg_info, frequency=freq, s=s, theta=theta, phi=phi, pattern=intensity)


def mesh_plot(path, target, hybrid):
    with h5py.File(path, "r") as data:
        mesh = data["dgtd"]
        vertices = mesh["vertices"][:] * 1000
        if hybrid:
            vertices -= 64
        xyz = vertices[mesh["tet"][:]]
        tris = vertices[mesh["tri"][:]]
        groups = mesh["tri_names"].asstr()[:][mesh["tri_group"][:]]
    fig = plt.figure(figsize=(11, 4.8), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    for label, color in (("pec", "#aed0dc"), ("feed", "#f59c50")):
        shell = tris[groups == label]
        ax.add_collection3d(Poly3DCollection(shell, facecolor=color, edgecolor="#28435a", linewidth=0.5))
    ax.set(xlim=(-23, 23), ylim=(-23, 23), zlim=(-23, 25), xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(26, -54)
    ax.set_title("PEC guide, flare and open aperture")
    cut = fig.add_subplot(122)
    if hybrid:
        for v in np.arange(-64, 65, 2):
            cut.axhline(v, color="#a7bace", lw=0.30, zorder=0)
            cut.axvline(v, color="#a7bace", lw=0.30, zorder=0)
        cut.add_patch(Rectangle((-42, -44), 88, 88, color="white"))
    segments = []
    for tet in xyz[(xyz[:, :, 1].min(axis=1) < 0) & (xyz[:, :, 1].max(axis=1) > 0)]:
        points = [p[[2, 0]] for p in tet if p[1] == 0]
        for i, j in combinations(range(4), 2):
            a, b = tet[i], tet[j]
            if a[1] * b[1] < 0:
                points.append((a - a[1] / (b[1] - a[1]) * (b - a))[[2, 0]])
        if len(points) >= 3:
            pts = np.array(points)
            rel = pts - pts.mean(axis=0)
            order = np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))
            segments.append(pts[np.r_[order, order[0]]])
    cut.add_collection(LineCollection(segments, colors="#466c85", linewidths=0.37))
    for sign in (-1, 1):
        cut.plot([-20, -8, 22], np.array([11.43, 11.43, 21]) * sign, c="#9a3c15", lw=1.8)
    cut.plot([-20, -20], [-11.43, 11.43], c="#ee8c38", lw=2)
    cut.add_patch(
        Rectangle((-25, -26), 53, 52, fill=False, linestyle="--", edgecolor="#087e69", lw=1.6, label="NTFF box")
    )
    cut.add_patch(Rectangle((-42, -44), 88, 88, fill=False, edgecolor="#28435a", lw=1.1, label="DG boundary"))
    lim = 65 if hybrid else 49
    cut.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xlabel="z (mm)",
        ylabel="x (mm)",
        aspect="equal",
        title="Yee cells and DG tetrahedra at y = 0" if hybrid else "Tetrahedral section at y = 0",
    )
    cut.legend(loc="upper left", fontsize=8)
    fig.savefig(target, dpi=170)
    plt.close(fig)


def main(folder):
    paths = [
        ("Cython · coarser", "horn_cython"),
        ("CUDA · coarser", "horn_cuda"),
        ("CUDA · coarse", "horn_coarse_cuda"),
        ("Yee + DG · CUDA", "horn_hybrid_cuda"),
    ]
    runs = {name: read_run(folder / (stem + ".h5")) for name, stem in paths}
    mesh_plot(folder / "horn_hybrid_cuda.h5", folder / "horn_mesh.png", True)
    colors = ["#43576e", "#1e6594", "#d07727", "#16846d"]
    lines = [":", "-", "--", "-."]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True, layout="constrained")
    for (name, r), color, style in zip(runs.items(), colors, lines):
        f = r["frequency"] / 1e9
        axes[0].plot(f, 20 * np.log10(abs(r["s"])), style, color=color, label=name)
        axes[1].plot(f, np.rad2deg(np.unwrap(np.angle(r["s"]))), style, color=color)
    axes[0].set(ylabel="|S11| (dB)", title="TE₁₀ reflection at the WR-90 feed plane")
    axes[0].legend(fontsize=9, ncol=2)
    axes[1].set(xlabel="Frequency (GHz)", ylabel="S11 phase (degrees)")
    for ax in axes:
        ax.grid(alpha=0.22)
    fig.savefig(folder / "horn_s11.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "polar"}, figsize=(10, 5), layout="constrained")
    for ax, phi0, title in zip(axes, (90, 0), ("E-plane · yz", "H-plane · xz")):
        for (name, r), c, style in zip(runs.items(), colors, lines):
            left, right = r["phi"] == (phi0 + 180), r["phi"] == phi0
            angles = np.r_[-r["theta"][left][::-1], r["theta"][right]]
            field = np.r_[r["pattern"][left][::-1], r["pattern"][right]]
            ax.plot(np.deg2rad(angles), np.maximum(-20, field), style, c=c, label=name)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set(ylim=(-20, 15), yticks=(-15, -5, 5, 15), title=title)
        ax.tick_params(labelsize=8)
    fig.suptitle("10 GHz directivity (dBi) · boresight at 0°")
    axes[1].legend(loc="lower left", bbox_to_anchor=(0.6, -0.14), fontsize=8)
    fig.savefig(folder / "horn_farfield.png", dpi=170)
    plt.close(fig)
    with (folder / "horn_s11.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "frequency_Hz", "S11_real", "S11_imag", "S11_dB"])
        for r in runs.values():
            writer.writerows(
                (r["path"], f, s.real, s.imag, 20 * np.log10(abs(s))) for f, s in zip(r["frequency"], r["s"])
            )
    with (folder / "horn_farfield.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "frequency_Hz", "theta_deg", "phi_deg", "directivity_dBi"])
        for r in runs.values():
            writer.writerows((r["path"], 1e10, t, p, d) for t, p, d in zip(r["theta"], r["phi"], r["pattern"]))
    hybrid_cpu = read_run(folder / "horn_hybrid_cython.h5")
    report = {r["path"]: r["info"] for r in runs.values()}
    report[hybrid_cpu["path"]] = hybrid_cpu["info"]
    for key, cpu, gpu in (
        ("standalone_parity", runs["Cython · coarser"], runs["CUDA · coarser"]),
        ("hybrid_parity", hybrid_cpu, runs["Yee + DG · CUDA"]),
    ):
        if cpu["info"]["mesh_sha256"] != gpu["info"]["mesh_sha256"]:
            raise ValueError(f"{key} requires identical CPU and CUDA meshes")
        report[key] = dict(
            max_abs_complex_S11=float(np.max(np.abs(cpu["s"] - gpu["s"]))),
            max_abs_directivity_dB=float(np.max(abs(cpu["pattern"] - gpu["pattern"]))),
        )
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
