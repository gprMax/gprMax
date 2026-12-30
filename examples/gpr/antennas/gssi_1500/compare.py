"""Compare three GSSI 1500 A-scans with FDTD and continuous DGTD bowties.

Use --gpu 0 for CUDA, --plot-only to reread the eight HDF5 files, or
--data gssi_1500.npz to replot with NumPy and Matplotlib alone.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SHOTS = (9, 27, 45)
CENTRE = 27
MESHES = ("fdtd", "fine", "finer", "extra_fine")
PROBES = ("bowtie", "soil")
NAVY, ORANGE, TEAL = "#193e59", "#bf5014", "#007973"


def cases(shot):
    return MESHES if shot == CENTRE else MESHES[:2]


def pec_facets(patch, x, preset):
    """Check the fitted metal area and the continuity of the three host layers."""
    if patch.attrs["order"] != 2 or patch.attrs["geometry_order"] != 1:
        raise ValueError(f"Unexpected field or geometry order in {patch.name}")
    if patch.attrs["mesh_mode"] != "imported":
        sizing = json.loads(patch.attrs["mesh_sizing"])
        if (sizing["preset"], sizing["max_frequency_hz"]) != (preset, 5.6e9):
            raise ValueError(f"Unexpected mesh in {patch.name}")
    np.testing.assert_array_equal(patch.attrs["yee_layer_index"], [174, 176])
    np.testing.assert_array_equal(
        json.loads(patch.attrs["yee_layer_materials"]), ["hdpe", "pcb", "absorber1"]
    )
    pec = list(patch["tri_names"].asstr()[:]).index("pec")
    triangles = patch["tri"][:][patch["tri_group"][:] == pec]
    xyz = 1e3 * patch["vertices"][:][triangles]
    np.testing.assert_allclose(xyz[:, :, 2], 174)
    areas = (
        np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1)
        / 2
    )
    np.testing.assert_allclose(areas.sum(), 2 * (22 * 14 / 2 + 22 * 15), rtol=1e-10)
    return xyz[:, :, :2] - [x, 73.5]


def read_case(out, x, variant):
    """Compare the same oriented 1 mm gap and a common soil receiver."""
    from gprMax.toolboxes.Utilities.trace_time import read_time_history

    np.testing.assert_array_equal(out.attrs["nx_ny_nz"], [480, 148, 235])
    np.testing.assert_array_equal(out.attrs["dx_dy_dz"], [0.001] * 3)
    mesh = {}
    if variant == "fdtd":
        source = out["ports/port1"]
        np.testing.assert_array_equal(source.attrs["GridPosition"], [x + 29, 73, 174])
        np.testing.assert_array_equal(
            out["rxs/rx1"].attrs["GridPosition"], [x - 30, 73, 174]
        )
        received = read_time_history(out["rxs/rx1/Ey"])
        ey = received.samples
        soil = out["rxs/rx2"]
    else:
        source = out["dgtd/tx/ports/source"]
        load = out["dgtd/rx/ports/receive"]
        for role, port, axis in (("tx", source, x + 29), ("rx", load, x - 30)):
            for key, y in (("P1", 73), ("P2", 74)):
                np.testing.assert_allclose(1e3 * port.attrs[key], [axis, y, 174])
            patch = out[f"dgtd/{role}"]
            facets = pec_facets(patch, axis, variant)
            mesh[f"{variant}_{role}_tetrahedra"] = len(patch["tet"])
            if role == "rx" and variant == "extra_fine":
                mesh["pec_triangles_mm"] = facets
        np.testing.assert_allclose(load.attrs["Conductance"], 1 / 925)
        received = read_time_history(load["Vtotal"])
        np.testing.assert_allclose(
            received.samples, 925 * load["Inetwork"][:], atol=1e-14
        )
        # V = -integral E.dl. Convert the measured voltage to a gap average.
        ey = -received.samples / load.attrs["GapLength"]
        soil = out["rxs/rx1"]

    # The Yee and DGTD generators are evaluated at different physical times.
    generator = out["srcs/src1/excitation"] if variant == "fdtd" else source
    np.testing.assert_allclose(generator.attrs["Resistance"], 230)
    t = source["time"][:].astype(float)
    pulse = np.exp(-2 * np.pi**2 * (1.71e9 * t - 1) ** 2)
    np.testing.assert_allclose(source["Vgenerator"][:], pulse, atol=1e-6)
    np.testing.assert_array_equal(soil.attrs["GridPosition"], [240, 73, 106])
    field = read_time_history(soil["Ey"])
    np.testing.assert_array_equal(received.time, field.time)
    if not np.any(ey) or not np.any(field.samples):
        raise ValueError(f"Missing signal in {out.filename}")
    return received.time, ey, field.samples, mesh


def collect(folder, model):
    import h5py

    import gprMax as g

    x = model.centre_mm(CENTRE)
    data = {"x_mm": np.array([model.centre_mm(shot) for shot in SHOTS]), "shots": SHOTS}
    # Store the stepped PEC outline from the library alongside the actual
    # triangles fitted in the DGTD run. Plotting needs neither model nor mesh.
    origin = np.array([x - 30, 73.5])
    rectangles, links = [], []
    for obj in model.build_scene(CENTRE).geometry_objects:
        if not isinstance(obj, (g.Plate, g.Edge)) or obj.kwargs["material_id"] != "pec":
            continue
        ends = 1e3 * np.array([obj.kwargs[key][:2] for key in ("p1", "p2")]) - origin
        if abs(ends[0, 0]) < 12:
            (rectangles if isinstance(obj, g.Plate) else links).append(ends)
    data.update(stepped_plates_mm=rectangles, links_mm=links)
    fields = {f"{variant}_{probe}": [] for variant in MESHES for probe in PROBES}
    translated = {}
    for shot in SHOTS:
        for variant in cases(shot):
            with h5py.File(folder / f"{variant}_{shot:02}.h5") as out:
                t, bowtie, soil, mesh = read_case(out, model.centre_mm(shot), variant)
                if variant == "fine":
                    for role in ("tx", "rx"):
                        patch = out[f"dgtd/{role}"]
                        points = patch["vertices"][:] - [
                            model.centre_mm(shot) * 1e-3,
                            0,
                            0,
                        ]
                        corners, tets = translated.setdefault(
                            role, (points, patch["tet"][:])
                        )
                        np.testing.assert_allclose(points, corners, atol=1e-12, rtol=0)
                        np.testing.assert_array_equal(patch["tet"][:], tets)
                source = out[
                    "ports/port1" if variant == "fdtd" else "dgtd/tx/ports/source"
                ]
                for key in ("time", "Vgenerator", "Vtotal"):
                    fields.setdefault(f"{variant}_tx_{key}", []).append(source[key][:])
            np.testing.assert_array_equal(data.setdefault("time_s", t), t)
            if fields["fdtd_soil"] and fields["fdtd_soil"][0].dtype != soil.dtype:
                raise ValueError("Inconsistent Yee precision")
            fields[f"{variant}_bowtie"].append(bowtie)
            fields[f"{variant}_soil"].append(soil)
            for key, value in mesh.items():
                if key == "pec_triangles_mm":
                    data[key] = value
                else:
                    data.setdefault(key, []).append(value)
    data.update({name: np.column_stack(traces) for name, traces in fields.items()})
    centre = SHOTS.index(CENTRE)
    for role in ("tx", "rx"):
        counts = [
            data[f"{v}_{role}_tetrahedra"][centre if v == "fine" else 0]
            for v in MESHES[1:]
        ]
        if np.any(np.diff(counts) <= 0):
            raise ValueError(
                "The mesh sensitivity check requires successively finer meshes"
            )
    return data


def relative_l2(reference, trial):
    """Full-record percent difference without gain or timing adjustment."""
    ref = np.asarray(reference, dtype=float)
    return (
        100 * np.linalg.norm(np.asarray(trial, dtype=float) - ref) / np.linalg.norm(ref)
    )


def rows(data):
    time = data["time_s"] * 1e9
    gate = (time >= 2) & (time < 4)
    for col, shot in enumerate(data["shots"]):
        for probe in PROBES:
            for case in cases(shot):
                idx = col if case in ("fdtd", "fine") else 0
                signal = data[f"{case}_{probe}"][:, idx]
                yield {
                    "shot": shot,
                    "x_mm": data["x_mm"][col],
                    "probe": probe,
                    "case": case,
                    "peak_tx_voltage_V": data[f"{case}_tx_Vtotal"][:, idx].max(),
                    "min_2_to_4_ns_V_per_m": signal[gate].min(),
                    "min_time_ns": time[gate][signal[gate].argmin()],
                    "l2_vs_fdtd_percent": relative_l2(
                        data[f"fdtd_{probe}"][:, col], signal
                    ),
                    "l2_vs_extra_fine_percent": (
                        relative_l2(data[f"extra_fine_{probe}"][:, 0], signal)
                        if shot == CENTRE
                        else ""
                    ),
                }


def plot_geometry(folder, data):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.2), layout="constrained")
    yee, dg, close = axes
    for lower, upper in data["stepped_plates_mm"]:
        yee.add_patch(Rectangle(lower, *(upper - lower), facecolor=NAVY, linewidth=0))
    for segment in data["links_mm"]:
        yee.plot(*segment.T, color=NAVY, lw=1.8)
    for ax in (dg, close):
        ax.add_collection(
            PolyCollection(
                data["pec_triangles_mm"],
                facecolors="#ffc9a3",
                edgecolors=ORANGE,
                linewidths=0.4,
            )
        )
    for ax, title in zip(axes, ("FDTD", "DGTD", "DGTD terminal")):
        ax.set_title(title, color=NAVY, weight="bold", loc="left")
        ax.plot([0, 0], [-0.5, 0.5], color=TEAL, lw=2.6, solid_capstyle="butt")
        ax.set(xlim=(-13, 13), ylim=(-18, 18), xlabel="x offset (mm)", aspect="equal")
        ax.spines[["top", "right"]].set_visible(False)
    yee.set_ylabel("y offset from gap centre (mm)")
    close.set(xlim=(-2.6, 2.6), ylim=(-3.6, 3.6))
    close.annotate(
        "1 mm",
        xy=(0, 0),
        xytext=(0.8, 0),
        va="center",
        color=TEAL,
        arrowprops={"arrowstyle": "-", "color": TEAL},
    )
    fig.savefig(folder / "gssi_1500_geometry.png", dpi=180)
    plt.close(fig)


def plot(folder, data):
    import matplotlib.pyplot as plt

    plot_geometry(folder, data)
    records = list(rows(data))
    with (folder / "metrics.csv").open("w", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=records[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    for variant in MESHES[1:]:
        print(
            variant,
            "Tx and Rx tetrahedra",
            *(data[f"{variant}_{r}_tetrahedra"] for r in ("tx", "rx")),
        )
    print((folder / "metrics.csv").read_text())

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.7), sharex=True, sharey="row")
    t = 1e9 * data["time_s"]
    for col, shot in enumerate(data["shots"]):
        title = f"Shot {shot}   ·   x = {data['x_mm'][col]} mm"
        axes[0, col].set_title(title, color=NAVY, weight="bold", loc="left")
        axes[1, col].set_xlabel("Time (ns)")
        for row, probe in enumerate(PROBES):
            axis = axes[row, col]
            axis.plot(
                t, data[f"fdtd_{probe}"][:, col], color=NAVY, lw=1.8, label="FDTD"
            )
            axis.plot(
                t,
                data[f"fine_{probe}"][:, col],
                color=ORANGE,
                lw=1.6,
                ls="--",
                label="FDTD + DGTD (fine)",
            )
            if shot == CENTRE:
                axis.plot(
                    t,
                    data[f"finer_{probe}"][:, 0],
                    color="#785b9a",
                    lw=1.7,
                    ls=":",
                    label="FDTD + DGTD (finer)",
                )
                axis.plot(
                    t,
                    data[f"extra_fine_{probe}"][:, 0],
                    color=TEAL,
                    lw=1.2,
                    label="FDTD + DGTD (extra fine)",
                )
            axis.set_xlim(0, 6)
            axis.set_xticks(range(7))
            axis.grid(alpha=0.18)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel(r"Bowtie $E_y$ (V/m)")
    axes[1, 0].set_ylabel(r"Soil $E_y$ (V/m)")
    fig.legend(
        *axes[0, 1].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(folder / "gssi_1500.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("gssi_1500_comparison"))
    parser.add_argument("--gpu", type=int, help="CUDA device index. Default is CPU.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plot-only", action="store_true", help="Read existing HDF5 files"
    )
    mode.add_argument("--data", type=Path, help="Replot a saved NPZ archive")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.data:
        with np.load(args.data) as data:
            plot(args.output, data)
        return
    if __package__:
        from . import cylinder_Bscan_GSSI_1500 as model
    else:
        import cylinder_Bscan_GSSI_1500 as model

    if not args.plot_only:
        meshes = model.reference_meshes(args.output / "bowtie", "fine")
        for shot in SHOTS:
            for variant in cases(shot):
                model.run(
                    args.output / f"{variant}_{shot:02}",
                    shots=[shot],
                    subgrid=variant != "fdtd",
                    preset=variant,
                    gpu=args.gpu,
                    meshes=meshes if variant == "fine" else None,
                )
    data = collect(args.output, model)
    np.savez_compressed(args.output / "gssi_1500.npz", **data)
    plot(args.output, data)


if __name__ == "__main__":
    main()
