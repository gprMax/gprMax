"""Compare GSSI 1500 A-scans with FDTD, standalone DGTD and antenna subgrids.

Use --gpu 0 for CUDA, --plot-only to reread the eight Yee and subgrid
HDF5 files, or --data gssi_1500.npz to replot with NumPy and Matplotlib
alone. Add --standalone DIR to include standalone DGTD runs.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SHOTS = (9, 27, 45)
CENTRE = 27
MESHES = ("fdtd", "fine", "finer", "extra_fine")
STANDALONE = {
    "standalone": "base",
    "standalone_refined": "refined",
    "standalone_curved": "curved",
}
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


def check_generator(source, excitation):
    """The Yee and DGTD generators sample the same pulse on their own clocks."""
    np.testing.assert_allclose(excitation.attrs["Resistance"], 230)
    t = source["time"][:].astype(float)
    pulse = np.exp(-2 * np.pi**2 * (1.71e9 * t - 1) ** 2)
    np.testing.assert_allclose(source["Vgenerator"][:], pulse, atol=1e-6)


def read_gap(source, load, x):
    """Return the voltage at the same directed, resistively loaded 1 mm gap."""
    from gprMax.toolboxes.Utilities.trace_time import read_time_history

    for port, axis in ((source, x + 29), (load, x - 30)):
        for key, y in (("P1", 73), ("P2", 74)):
            np.testing.assert_allclose(1e3 * port.attrs[key], [axis, y, 174])
        np.testing.assert_allclose(port.attrs["GapLength"], 0.001)
    np.testing.assert_allclose(load.attrs["Conductance"], 1 / 925)
    received = read_time_history(load["Vtotal"])
    np.testing.assert_allclose(received.samples, 925 * load["Inetwork"][:], atol=1e-14)
    return received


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
        for role, axis in (("tx", x + 29), ("rx", x - 30)):
            patch = out[f"dgtd/{role}"]
            facets = pec_facets(patch, axis, variant)
            mesh[f"{variant}_{role}_tetrahedra"] = len(patch["tet"])
            if role == "rx" and variant == "extra_fine":
                mesh["pec_triangles_mm"] = facets
        received = read_gap(source, load, x)
        # V = -integral E.dl. Convert the measured voltage to a gap average.
        ey = -received.samples / load.attrs["GapLength"]
        soil = out["rxs/rx1"]

    generator = out["srcs/src1/excitation"] if variant == "fdtd" else source
    check_generator(source, generator)
    np.testing.assert_array_equal(soil.attrs["GridPosition"], [240, 73, 106])
    field = read_time_history(soil["Ey"])
    np.testing.assert_array_equal(received.time, field.time)
    if not np.any(ey) or not np.any(field.samples):
        raise ValueError(f"Missing signal in {out.filename}")
    return received.time, ey, field.samples, mesh


def read_standalone(out, x):
    """Keep the native clock, transmitter voltages and measured fields."""
    from gprMax.toolboxes.Utilities.trace_time import read_time_history

    source, load = out["ports/source"], out["ports/receive"]
    check_generator(source, source)
    received = read_gap(source, load, x)
    transmit = read_time_history(source["Vtotal"])
    soil = out["rxs/rx1"]
    # The Yee Ey edge starts at y = 73 mm and is centred at y = 73.5 mm.
    np.testing.assert_allclose(1e3 * soil.attrs["Position"], [240, 73.5, 106])
    field = read_time_history(soil["Ey"])
    np.testing.assert_array_equal(received.time, field.time)
    np.testing.assert_array_equal(transmit.time, field.time)
    np.testing.assert_allclose(field.time[[0, -1]], [0, 6e-9], atol=1e-20)
    if not np.any(received.samples) or not np.any(field.samples):
        raise ValueError(f"Missing signal in {out.filename}")
    mesh = out["dgtd"]
    return {
        "time_s": field.time,
        "bowtie": -received.samples / load.attrs["GapLength"],
        "soil": field.samples,
        "tx_Vtotal": transmit.samples,
        "tx_Vgenerator": source["Vgenerator"][:],
        "tetrahedra": len(mesh["tet"]),
        "order": mesh.attrs["order"],
        "geometry_order": mesh.attrs["geometry_order"],
    }


def cylinder_section(mesh):
    """Cut the centre shot's stored elements and PEC facets at y = 73.5 mm."""
    from gprMax.dgtd.reference import ReferenceTet

    reference = ReferenceTet(int(mesh.attrs["geometry_order"]))
    xyz = mesh["vertices"][:] * 1e3 - [240, 73.5, 80]

    def local_cells(name):
        cells = mesh[name][:]
        # Cull cells outside a 32 mm square around the cylinder axis.
        p = xyz[cells]
        half = np.array([16, 0, 16])
        crosses = (p.min(axis=1) < half) & (p.max(axis=1) > -half)
        return cells[crosses.all(axis=1)]

    if reference.order == 1:
        cells, walls = local_cells("tet"), local_cells("tri")
    elif reference.order == 2:
        cells, walls = local_cells("tet10"), local_cells("tri6")
    else:
        raise ValueError("This example plots linear and quadratic geometry")
    faces = cells[:, reference.faces].reshape(-1, reference.triangle.count)
    _, indices = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)

    # Sample the actual quadratic mapping on an eight-way subdivision
    # of each edge. Straight triangles need only their three corners.
    triangles = np.eye(3)[None, :, :]
    if reference.order == 2:
        for _ in range(3):
            mid = 0.5 * (triangles + np.roll(triangles, -1, axis=1))
            left = np.roll(mid, 1, axis=1)
            corners = np.stack((triangles, mid, left), axis=2).reshape(-1, 3, 3)
            triangles = np.concatenate((corners, mid))
    basis = reference.triangle.basis(triangles.reshape(-1, 3))

    def section(connectivity):
        a = (basis @ xyz[connectivity]).reshape(-1, 3, 3)
        b = np.roll(a, -1, axis=1)
        crosses = (a[:, :, 1] < 0) != (b[:, :, 1] < 0)
        start = a[crosses]
        direction = b[crosses] - start
        points = start - direction * (start[:, 1:2] / direction[:, 1:2])
        return points[:, [0, 2]].reshape(-1, 2, 2)

    # Order vertices of the closed PEC cross-section around the cylinder.
    boundary = np.unique(section(walls).reshape(-1, 2).round(10), axis=0)
    order = np.argsort(np.arctan2(boundary[:, 1], boundary[:, 0]))
    return {"section_mm": section(faces[indices]), "cylinder_mm": boundary[order]}


def add_standalone(data, folder):
    """Combine three shots and any additional meshes at the centre position."""
    import h5py

    files = {("standalone", s): f"shot{s:02}.h5" for s in SHOTS if s != CENTRE}
    files["standalone", CENTRE] = "center.h5"
    for case, preset in STANDALONE.items():
        if case == "standalone":
            continue
        path = folder / f"{preset}.h5"
        if path.exists():
            files[case, CENTRE] = path.name
    # A new set of runs replaces any standalone traces in the input archive.
    data = {k: v for k, v in data.items() if not k.startswith("standalone_")}
    positions = dict(zip(data["shots"], data["x_mm"], strict=True))
    for (case, shot), name in files.items():
        with h5py.File(folder / name) as out:
            record = read_standalone(out, positions[shot])
            if shot == CENTRE:
                record.update(cylinder_section(out["dgtd"]))
        for key, value in record.items():
            data[f"{case}_{shot:02}_{key}"] = value
    return data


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


def relative_l2(reference_time, reference, time, trial):
    """Compare on the reference clock over the common interval, without extrapolation."""
    shared = (reference_time >= time[0]) & (reference_time <= time[-1])
    ref = np.asarray(reference[shared], dtype=float)
    matched = np.interp(reference_time[shared], time, trial)
    return 100 * np.linalg.norm(matched - ref) / np.linalg.norm(ref)


def standalone_cases(data, shot):
    return [case for case in STANDALONE if f"{case}_{shot:02}_time_s" in data]


def trace(data, col, case, probe):
    """Return native time, observed field and peak transmitted voltage."""
    if case in STANDALONE:
        key = f"{case}_{data['shots'][col]:02}"
        return data[f"{key}_time_s"], data[f"{key}_{probe}"], data[f"{key}_tx_Vtotal"].max()
    idx = col if case in ("fdtd", "fine") else 0
    return data["time_s"], data[f"{case}_{probe}"][:, idx], data[f"{case}_tx_Vtotal"][:, idx].max()


def rows(data):
    for col, shot in enumerate(data["shots"]):
        for probe in PROBES:
            for case in (*cases(shot), *standalone_cases(data, shot)):
                t, signal, tx = trace(data, col, case, probe)
                time = t * 1e9
                gate = (time >= 2) & (time < 4)
                # Only the norms need a common clock. Keep peak times
                # and amplitudes on the unmodified recorded traces.
                curved_error = ""
                if "standalone_curved" in standalone_cases(data, shot):
                    ref_time, reference, _ = trace(data, col, "standalone_curved", probe)
                    curved_error = relative_l2(ref_time, reference, t, signal)
                yield {
                    "shot": shot,
                    "x_mm": data["x_mm"][col],
                    "probe": probe,
                    "case": case,
                    "peak_tx_voltage_V": tx,
                    "min_2_to_4_ns_V_per_m": signal[gate].min(),
                    "min_time_ns": time[gate][signal[gate].argmin()],
                    "l2_vs_fdtd_percent": relative_l2(
                        data["time_s"], data[f"fdtd_{probe}"][:, col], t, signal
                    ),
                    "l2_vs_extra_fine_percent": (
                        relative_l2(data["time_s"], data[f"extra_fine_{probe}"][:, 0], t, signal)
                        if shot == CENTRE
                        else ""
                    ),
                    "l2_vs_standalone_curved_percent": curved_error,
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


def plot_cylinder(folder, data):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Circle

    variants = standalone_cases(data, CENTRE)
    count = len(variants) + 1
    fig, axes = plt.subplots(1, count, figsize=(3.15 * count, 3.45), layout="constrained")
    # The axis-aligned Yee cylinder includes a 1 mm cell if its centre
    # lies inside the circle. Draw the same cell-centre test here.
    grid = np.arange(-16, 17)
    centres = grid[:-1] + 0.5
    metal = centres[:, None] ** 2 + centres[None, :] ** 2 <= 10**2
    axes[0].pcolormesh(
        grid, grid, metal, cmap=ListedColormap(["#eef6fa", NAVY]),
        edgecolors="#9cb9c9", linewidth=0.35,
    )
    labels = ["FDTD · 1 mm cells"]
    for axis, case in zip(axes[1:], variants, strict=True):
        key = f"{case}_{CENTRE:02}"
        labels.append(f"P{data[key + '_order']}/Q{data[key + '_geometry_order']} · {STANDALONE[case]}")
        axis.set_facecolor("#eef6fa")
        axis.add_collection(LineCollection(data[f"{key}_section_mm"], colors="#7097ad", linewidths=0.55))
        axis.fill(*data[f"{key}_cylinder_mm"].T, color=NAVY, lw=0, zorder=3)
    for axis, title in zip(axes, labels, strict=True):
        axis.set_title(title, color=NAVY, weight="bold", loc="left")
        axis.add_patch(Circle((0, 0), 10, fill=False, ec="#f59f43", lw=1.2, ls="--", zorder=4))
        axis.set(aspect="equal", xlim=(-15, 15), ylim=(-15, 15), xlabel="x offset (mm)")
    axes[0].set_ylabel("z offset (mm)")
    fig.savefig(folder / "gssi_1500_cylinder.png", dpi=200)
    plt.close(fig)


def plot(folder, data):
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
    for shot in data["shots"]:
        for case in standalone_cases(data, shot):
            key = f"{case}_{shot:02}"
            print(key, data[f"{key}_tetrahedra"], "tetrahedra,", len(data[f"{key}_time_s"]), "samples")
    print((folder / "metrics.csv").read_text())
    plot_traces(folder / "gssi_1500.png", data, standalone=False)
    if standalone_cases(data, CENTRE):
        plot_cylinder(folder, data)
        plot_traces(folder / "gssi_1500_standalone.png", data, standalone=True)


def plot_traces(path, data, *, standalone):
    import matplotlib.pyplot as plt

    styles = {
        "fdtd": ("FDTD", NAVY, 1.8, "-"),
        "fine": ("FDTD + DGTD (fine)", ORANGE, 1.6, "--"),
        "finer": ("FDTD + DGTD (finer)", "#785b9a", 1.7, ":"),
        "extra_fine": ("FDTD + DGTD (extra fine)", TEAL, 1.2, "-"),
    }
    for case, color, style in zip(STANDALONE, (ORANGE, "#785b9a", TEAL), ("--", ":", "-"), strict=True):
        if case in standalone_cases(data, CENTRE):
            field = data[f"{case}_{CENTRE:02}_order"]
            geometry = data[f"{case}_{CENTRE:02}_geometry_order"]
            label = f"DGTD P{field}/Q{geometry} ({STANDALONE[case]})"
            styles[case] = (label, color, 1.6, style)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.7), sharex=True, sharey="row")
    for col, shot in enumerate(data["shots"]):
        title = f"Shot {shot}   ·   x = {data['x_mm'][col]} mm"
        axes[0, col].set_title(title, color=NAVY, weight="bold", loc="left")
        axes[1, col].set_xlabel("Time (ns)")
        variants = ("fdtd", *standalone_cases(data, shot)) if standalone else cases(shot)
        for row, probe in enumerate(PROBES):
            axis = axes[row, col]
            for case in variants:
                t, signal, _ = trace(data, col, case, probe)
                label, color, width, style = styles[case]
                axis.plot(t * 1e9, signal, color=color, lw=width, ls=style, label=label)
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
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("gssi_1500_comparison"))
    parser.add_argument("--gpu", type=int, help="CUDA device index. Default is CPU.")
    parser.add_argument(
        "--standalone", type=Path, metavar="DIR",
        help="Add standalone shot09.h5, center.h5, shot45.h5 and optional refined.h5 and curved.h5",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plot-only", action="store_true", help="Read existing HDF5 files"
    )
    mode.add_argument("--data", type=Path, help="Replot a saved NPZ archive")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.data:
        with np.load(args.data) as archive:
            data = dict(archive)
    else:
        data = run_or_read(args)
    if args.standalone:
        data = add_standalone(data, args.standalone)
    if not args.data or args.standalone:
        np.savez_compressed(args.output / "gssi_1500.npz", **data)
    plot(args.output, data)


def run_or_read(args):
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
    return collect(args.output, model)


if __name__ == "__main__":
    main()
