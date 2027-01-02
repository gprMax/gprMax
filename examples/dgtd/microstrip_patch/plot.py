"""Replot the stored samples or extract a new three-solver patch comparison."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Rectangle

from examples.dgtd._shared.antenna import STYLES, read_samples, run_metadata, style_axes, write_summary, yee_metadata
from examples.dgtd._shared.coax_impedance import (
    dg_impedance,
    renormalize,
    vacuum_coax_impedance,
    yee_impedance,
)

HERE = Path(__file__).parent
DATA = HERE / "results"
P = json.loads((HERE / "geometry.json").read_text())
PATTERN_HZ = np.array(P["frequencies_GHz"]) * 1e9
S_HZ = np.array(sorted(P["frequencies_GHz"] + P["reflection_detail_GHz"])) * 1e9
POLAR = np.tile(np.arange(0, 181, 5), 2)
AZIMUTH = np.repeat([0, 90], 37)


def port_samples(g, method, z):
    if not (g["coefficient_valid_S"][:].all() and g["power_wave_valid_S"][:].all()):
        raise ValueError(f"Invalid {method} power-wave samples")
    np.testing.assert_allclose(g["frequency"][:], S_HZ)
    samples = renormalize(g["S"][0], z, P["reference_ohm"])
    if not np.isfinite(samples).all() or np.any(abs(samples) > 1.05):
        raise ValueError(f"Check {method} reflection and late-time stability of the passive patch")
    return samples


def cut_rows(method, fields):
    if fields.shape != (len(PATTERN_HZ), len(POLAR)) or not np.isfinite(fields).all():
        raise ValueError(f"Incomplete {method} far field")
    peak = fields.max(axis=1)
    if np.any(peak <= 0):
        raise ValueError(f"Empty {method} radiation cut")
    return pd.DataFrame(
        dict(
            method=method,
            Hz=np.repeat(PATTERN_HZ, len(POLAR)),
            theta_deg=np.tile(POLAR, len(peak)),
            phi_deg=np.tile(AZIMUTH, len(peak)),
            normalized_E=(fields / peak[:, None]).ravel(),
        )
    )


def comsol_data(paths):
    if not paths:
        s = read_samples(DATA / "s11.csv")
        cuts = read_samples(DATA / "patterns.csv")
        with np.load(DATA / "geometry.npz") as mesh:
            return s[s.method == "COMSOL"], cuts[cuts.method == "COMSOL"], mesh["fem_feed"]
    reference = pd.concat(pd.read_csv(path) for path in paths).sort_values(
        ["Hz", "phi_deg", "theta_deg"]
    )
    np.testing.assert_allclose(reference.Hz.unique(), S_HZ)
    if (
        not np.isfinite(reference.to_numpy()).all()
        or not (reference.groupby("Hz").size() == 74).all()
    ):
        raise ValueError("Incomplete COMSOL export")
    r = reference.groupby("Hz").first()
    for key in ("S11_re", "S11_im"):
        if reference.groupby("Hz")[key].std().max() > 1e-10:
            raise ValueError("COMSOL port reflection varies across angular samples")
    # The Numeric port exports a modal wave ratio at the annular feed plane.
    z = vacuum_coax_impedance(P["pin_radius"], P["bore_radius"])
    s = renormalize(r.S11_re.values + 1j * r.S11_im.values, z, P["reference_ohm"])
    reflection = pd.DataFrame(
        dict(method="COMSOL", Hz=S_HZ, S11_re=s.real, S11_im=s.imag, native_Z_ohm=z)
    )
    sampled = reference[reference.Hz.isin(PATTERN_HZ)]
    np.testing.assert_allclose(sampled.theta_deg, np.tile(POLAR, len(PATTERN_HZ)))
    np.testing.assert_allclose(sampled.phi_deg, np.tile(AZIMUTH, len(PATTERN_HZ)))
    components = [
        abs(sampled[key + "_re"] + 1j * sampled[key + "_im"]) ** 2 for key in ("Ex", "Ey", "Ez")
    ]
    cuts = cut_rows("COMSOL", np.sqrt(sum(components)).to_numpy().reshape(len(PATTERN_HZ), -1))
    fem_triangles = np.loadtxt(paths[0].with_name("port_mesh.csv"), delimiter=",").reshape(-1, 3, 3)
    np.testing.assert_allclose(fem_triangles[:, :, 2], P["port_z"], atol=1e-6)
    radii = np.linalg.norm(fem_triangles[:, :, :2] - P["feed_axis_xy"], axis=2)
    np.testing.assert_allclose(
        [radii.min(), radii.max()], [P["pin_radius"], P["bore_radius"]], atol=1e-6
    )
    return reflection, cuts, fem_triangles


def read_run(path, method="gprMax DGTD", modes=None):
    """Read one 50-ohm port spectrum and its two normalized pattern cuts."""
    with h5py.File(path) as data:
        port = data["eigenmode_ports/port1"]
        z = dg_impedance(port) if method == "gprMax DGTD" else yee_impedance(modes, S_HZ, 0.040)
        s = port_samples(port, method, z)
        group = data["ntff/box/frequency/ff"]
        np.testing.assert_allclose(group["frequencies"][:], PATTERN_HZ)
        ff = group["far_field/cuts"]
        np.testing.assert_allclose(ff["theta"][:], POLAR)
        np.testing.assert_allclose(ff["phi"][:], AZIMUTH)
        fields = np.hypot(abs(ff["fields/Etheta"][:]), abs(ff["fields/Ephi"][:]))
    return s, z, cut_rows(method, fields)


def port_edges(mesh):
    """Extract the nodal coordinates of each edge on the coax aperture, in mm."""
    xyz = mesh["vertices"][:] * 1000 - 40
    on_port = np.isclose(xyz[:, 2], P["port_z"])
    on_port &= np.linalg.norm(xyz[:, :2] - P["feed_axis_xy"], axis=1) <= P["bore_radius"] + 1e-6
    corners = on_port[mesh["tet"][:]]
    faces = corners.sum(axis=1) == 3
    if not faces.any():
        raise ValueError("DGTD mesh has no triangles on the specified port plane")
    key = {1: "tet", 2: "tet10", 3: "tet20"}[mesh.attrs["geometry_order"]]
    nodes = mesh[key][:][faces]
    bary = np.asarray(mesh[key].attrs.get("barycentric_nodes", np.eye(4)))
    edges = []
    for i, j in combinations(range(4), 2):
        on_edge = np.isclose(bary[:, i] + bary[:, j], 1)
        ordered = np.argsort(bary[on_edge, j])
        ids = nodes[corners[faces, i] & corners[faces, j]][:, on_edge][:, ordered]
        reverse = ids[:, 0] > ids[:, -1]
        ids[reverse] = ids[reverse, ::-1]
        edges.append(ids)
    return xyz[np.unique(np.vstack(edges), axis=0), :2]


def edge_curves(edges):
    """Evaluate the equispaced Lagrange nodes along each edge for display."""
    knots = np.linspace(0, 1, edges.shape[1])
    t = np.linspace(0, 1, 13)
    weights = [np.prod([(t - y) / (x - y) for y in knots if x != y], axis=0) for x in knots]
    return np.asarray(weights).T @ edges


def extract(args):
    spectra, cuts = [], []
    for method, path in (("gprMax DGTD", args.dgtd), ("gprMax FDTD", args.fdtd)):
        if path is None:
            saved = read_samples(DATA / "s11.csv")
            spectra.append(saved[saved.method == method])
            saved = read_samples(DATA / "patterns.csv")
            cuts.append(saved[saved.method == method])
            continue
        s, z, pattern = read_run(path, method, args.modes)
        spectra.append(
            pd.DataFrame(dict(method=method, Hz=S_HZ, S11_re=s.real, S11_im=s.imag, native_Z_ohm=z))
        )
        cuts.append(pattern)
    fem_s, fem_cut, fem_triangles = comsol_data(args.fem)
    spectra.append(fem_s)
    cuts.append(fem_cut)
    s, patterns = pd.concat(spectra), pd.concat(cuts)
    if not np.isfinite(s.select_dtypes("number")).all().all():
        raise ValueError("Nonfinite scattering data")
    s.to_csv(args.output / "s11.csv", index=False, lineterminator="\n")
    patterns.to_csv(args.output / "patterns.csv", index=False, lineterminator="\n")
    with h5py.File(args.dgtd) as h:
        edges = port_edges(h["dgtd"])
    archive = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    summary = {"dgtd": run_metadata(args.dgtd, S_HZ)}
    summary["fdtd"] = yee_metadata(args.fdtd, S_HZ) if args.fdtd else archive["fdtd"]
    if not args.fem:
        summary["comsol"] = archive["comsol"]
    write_summary(args.output, summary)
    if args.fdtd is None:
        with np.load(DATA / "geometry.npz") as mesh:
            feed, patch = mesh["yee_feed"], mesh["yee_patch"]
    else:
        with h5py.File(args.voxels) as vox:
            step = vox.attrs["dx_dy_dz"][2] * 1000
            metal_id = [v.decode().split("_", 2)[-1] for v in vox["material_keys"][:]].index("pec")
            labels = vox["data"]

            def metal_at(z):
                return labels[:, :, int(np.floor((z + 14) / step))] == metal_id

            feed, patch = metal_at(P["port_z"]), metal_at(2.5)
    np.savez_compressed(
        args.output / "geometry.npz",
        fem_feed=fem_triangles[:, :, :2],
        dgtd_edges=edges,
        yee_feed=feed,
        yee_patch=patch,
    )


def db(x):
    return 20 * np.log10(np.maximum(abs(x), 1e-9))


def plot(data, dest):
    s, cuts = read_samples(data / "s11.csv"), read_samples(data / "patterns.csv")
    for table in (s, cuts):
        if set(table.method) != set(STYLES):
            raise ValueError(
                f"Unexpected microstrip solver labels: {sorted(table.method.unique())}"
            )
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for name, style in STYLES.items():
        a = s[s.method == name]
        for ax in axes:
            ax.plot(
                a.Hz / 1e9,
                db(a.S11_re + 1j * a.S11_im),
                **style,
                label=name,
            )
    for ax, title in zip(axes, ("Sweep", "Near the reflection minimum")):
        ax.set(xlabel="Frequency (GHz)", ylabel=r"$|S_{11}|$ (dB, 50 Ω)", title=title)
    style_axes(axes)
    axes[0].legend(fontsize=8)
    axes[1].set_xlim(3.54, 3.86)
    fig.savefig(dest / "reflection.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(
        2, 3, figsize=(10, 5.6), layout="constrained", sharex=True, sharey=True
    )
    for row, phi in enumerate((0, 90)):
        for col, f in enumerate((3.5e9, 3.75e9, 5.5e9)):
            ax = axes[row, col]
            for name, style in STYLES.items():
                group = cuts[(cuts.method == name) & (cuts.Hz == f) & (cuts.phi_deg == phi)]
                ax.plot(group.theta_deg, db(group.normalized_E), markevery=4, label=name, **style)
            ax.set(
                title=f"{f/1e9:g} GHz · φ = {phi}°",
                xticks=np.arange(0, 181, 45),
                yticks=np.arange(-40, 1, 10),
                ylim=(-41, 1),
            )
    style_axes(axes)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Polar angle from +z (degrees)")
    fig.supylabel("Normalized total field (dB)")
    fig.savefig(dest / "patterns.png", dpi=140)
    plt.close(fig)
    with np.load(data / "geometry.npz") as geo:
        fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.4), layout="constrained")
        extent = (-26, 24, -22, 22)
        cmap = ListedColormap(["#edf3f4", "#477994"])
        axes[0].imshow(
            geo["yee_patch"].T, origin="lower", extent=extent, cmap=cmap, interpolation="nearest"
        )
        for lo, hi in ((P["board_min"], P["board_max"]), (P["patch_min"], P["patch_max"])):
            axes[0].add_patch(
                Rectangle(lo[:2], hi[0] - lo[0], hi[1] - lo[1], fill=False, color="#202934", lw=1)
            )
        axes[0].plot(0, 0, "+", color="#ffbd4c", ms=10)
        axes[0].set_title("Antenna, top view")
        axes[1].add_collection(
            PolyCollection(geo["fem_feed"], facecolors="none", edgecolors="#27272a", linewidths=0.6)
        )
        axes[1].set_title("COMSOL")
        axes[2].imshow(
            geo["yee_feed"].T, origin="lower", extent=extent, cmap=cmap, interpolation="nearest"
        )
        axes[2].set_title("gprMax FDTD")
        cell_mm = (extent[1] - extent[0]) / geo["yee_feed"].shape[0]
        cell_edges = np.arange(-5, 5 + cell_mm, cell_mm)
        axes[2].vlines(cell_edges, -5.4, 5.4, color="white", lw=0.35)
        axes[2].hlines(cell_edges, -5.4, 5.4, color="white", lw=0.35)
        axes[3].add_collection(
            LineCollection(
                edge_curves(geo["dgtd_edges"]), lw=0.65, color=STYLES["gprMax DGTD"]["color"]
            )
        )
        axes[3].set_title("gprMax DGTD")
        for ax in axes[1:]:
            for radius in (P["bore_radius"], P["pin_radius"]):
                ax.add_patch(Circle((0, 0), radius, fill=False, color="#a34a23", lw=1))
            ax.set(xlim=(-5.4, 5.4), ylim=(-5.4, 5.4))
        for ax in axes:
            ax.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
        fig.savefig(dest / "mesh.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--runs",
        type=Path,
        help="Directory containing the two simulations and exported Yee fields and voxels",
    )
    source.add_argument(
        "--dgtd", type=Path, help="Fresh DGTD result with the archived Yee comparison"
    )
    parser.add_argument(
        "--fem", type=Path, nargs="+", help="Use raw COMSOL Numeric port exports at the coax TEM impedance"
    )
    parser.add_argument("--output", type=Path, help="Override the output directory")
    args = parser.parse_args()
    if args.output is None:
        source_dir = args.runs or (args.dgtd.parent if args.dgtd else None)
        args.output = source_dir / "comparison" if source_dir else Path("figures/microstrip_patch")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.fem and not (args.runs or args.dgtd):
        parser.error("--fem requires --runs or --dgtd")
    args.fdtd = args.modes = None
    if args.runs:
        args.dgtd, args.fdtd = (args.runs / name for name in ("dgtd.h5", "fdtd.h5"))
        args.modes, args.voxels = (
            args.runs / name for name in ("patch_feed.modes.h5", "patch_voxels.h5")
        )
    if args.dgtd:
        extract(args)
    plot(args.output if args.dgtd else DATA, args.output)
