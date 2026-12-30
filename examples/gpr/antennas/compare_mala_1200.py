"""Compare the free-space MALA-like antenna on a Yee grid and two fitted DGTD meshes.

The antenna geometry comes from Craig Warren's MALA toolbox model
(https://doi.org/10.1190/1.3548506, CC BY-SA 4.0).
Run with --gpu 0 for CUDA or omit it for CPU. Use --data mala_1200.npz
to redraw the plots from the archived measurements with NumPy and Matplotlib.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

DOMAIN = (0.264, 0.189, 0.220)
DL = 0.001
STOP = 6e-9
OHMS = {"tx": 470, "rx": 150}
# Gmsh size targets in metres for the antenna, the two feeds and the surrounding air.
MESHES = {"coarse": (0.006, 0.0015, 0.016), "fine": (0.0045, 0.0012, 0.014)}
CASES = ("fdtd", "matched", *MESHES)


def antenna():
    from gprMax.toolboxes.GPRAntennaModels.MALA import antenna_like_MALA_1200

    return antenna_like_MALA_1200(0.132, 0.095, 0.100, resolution=DL)


def yee_model(matched):
    """Reuse the 1 mm model verbatim, or adjust only its chip conductivities."""
    import gprMax as g

    scene = g.Scene()
    scene.add(g.Domain(DOMAIN))
    scene.add(g.Discretisation((DL,) * 3))
    scene.add(g.TimeWindow(time=STOP))
    objects = antenna()
    # Two parallel edge chains represent each chip. An edge with conductivity
    # sigma has DC resistance 1/(sigma*DL) on this cubic grid.
    cells = {}
    for obj in objects:
        if isinstance(obj, g.Edge) and obj.kwargs["material_id"] != "pec":
            d = obj.kwargs
            cells[d["material_id"]] = round((d["p2"][1] - d["p1"][1]) / DL)
    for obj in objects:
        if matched and isinstance(obj, g.Material) and obj.kwargs["id"] in cells:
            key = obj.kwargs["id"]
            sigma = cells[key] / (2 * OHMS[key[:2]] * DL)
            obj = g.Material(**(obj.kwargs | {"se": sigma}))
        scene.add(obj)
    scene.add(g.Rx((0.179, 0.092, 0.096), id="below_skid", outputs=["Ey"]))
    if not matched:
        scene.add(g.GeometryObjectsWrite(
            p1=(0.072, 0.062, 0.105), p2=(0.210, 0.125, 0.107), filename="board",
        ))
    return scene


def contact_partitions():
    """Keep the 1 mm source gap and each adjacent PEC link in separate elements."""
    import gprMax as g

    # Partition the existing board and skid without changing their materials.
    for x in (0.103, 0.179):
        for j in range(3):
            y = 0.0915 + j * DL
            for z0, z1, material in ((0.103, 0.106, "hdpe"), (0.106, 0.108, "pcb")):
                yield g.Box(
                    p1=(x - 0.0015, y, z0), p2=(x + 0.0015, y + DL, z1),
                    material_id=material,
                )


def add_solids(gmsh, objects):
    """Construct the ordered antenna solids directly from the toolbox coordinates."""
    import gprMax as g
    from gprMax.dgtd.solid_cad import polygon

    occ = gmsh.model.occ
    domain = (3, occ.addBox(0, 0, 0, *DOMAIN))

    def shape(obj):
        d = obj.kwargs
        a, b = np.array(d["p1"]), np.array(d["p2"])
        if isinstance(obj, g.Box):
            return 3, occ.addBox(*a, *(b - a))
        if isinstance(obj, g.Cylinder):
            return 3, occ.addCylinder(*a, *(b - a), d["r"])
        return 2, polygon(occ, (a, b, d["p3"]))

    def boxes(material):
        return [o for o in objects if isinstance(o, g.Box) and o.kwargs["material_id"] == material]

    def covered_by_absorber(obj):
        # The factory cuts two temporary air boxes before filling them with absorber.
        a, b = np.array(obj.kwargs["p1"]), np.array(obj.kwargs["p2"])
        later = objects[objects.index(obj) + 1:]
        return any(
            o in later and np.all(a >= o.kwargs["p1"]) and np.all(b <= o.kwargs["p2"])
            for o in boxes("absorber")
        )

    cylinders = [o for o in objects if isinstance(o, g.Cylinder)]
    windows = [
        o for o in boxes("free_space")
        if np.allclose(np.subtract(o.kwargs["p2"], o.kwargs["p1"]), (0.002, 0.002, 0.038))
    ]
    posts = {
        id(shell): (bore, window)
        for shell, bore, window in zip(cylinders[:4], cylinders[4:], windows, strict=True)
    }
    skip = {id(o) for o in cylinders[4:] + windows}
    skip.update(id(o) for o in boxes("free_space") if covered_by_absorber(o))
    parts = []
    for obj in (*objects, *contact_partitions()):
        if id(obj) in skip or not isinstance(obj, (g.Box, g.Cylinder, g.Triangle)):
            continue
        entity = shape(obj)
        if id(obj) in posts:
            # The 2 mm slot just touches the circular rim. Union it with the
            # bore first to avoid artificial internal faces inside the air.
            bore, window = posts[id(obj)]
            hole = occ.fuse([shape(bore)], [shape(window)])[0]
            shell = occ.cut([entity], hole, removeTool=False)[0]
            parts.extend(((shell[0], "pec"), (hole[0], "free_space")))
        else:
            parts.append((entity, obj.kwargs["material_id"]))

    _, groups = occ.fragment([domain], [entity for entity, _ in parts])
    media = {v: "free_space" for v in groups[0]}
    sheets = []
    for (_, label), members in zip(parts, groups[1:], strict=True):
        for entity in members:
            if entity[0] == 3:
                media[entity] = label
            elif entity[0] == 2:
                sheets.append(entity)
    occ.remove([v for v, label in media.items() if label == "pec"], recursive=True)
    occ.synchronize()

    volumes = defaultdict(list)
    for v in gmsh.model.getEntities(3):
        volumes[media[v]].append(v[1])
    for material, ids in volumes.items():
        gmsh.model.addPhysicalGroup(3, ids, name=material)
    walls = [s for s in gmsh.model.getEntities(2) if len(gmsh.model.getAdjacencies(*s)[0]) == 1]
    gmsh.model.addPhysicalGroup(2, [s[1] for s in set(sheets + walls)], name="pec")
    area = sum(occ.getMass(*s) for s in sheets)
    if not np.isclose(area, 4 * 0.052 * 0.025 / 2):
        raise ValueError("The four 52 × 25 mm PEC triangles must be present")


def make_mesh(path, sizes, objects):
    """Mesh the complete CAD assembly in metres, with extra resolution at the gaps."""
    import gmsh

    body, gap, air = sizes
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("MALA")
        add_solids(gmsh, objects)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.option.setNumber("Mesh.MeshSizeMax", air)
        gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.5)
        boxes = [
            ((0.04, 0.04, 0.10), (0.224, 0.15, 0.146), body, 0.02),
            ((0.1, 0.09, 0.1), (0.106, 0.096, 0.108), gap, 0.006),
            ((0.176, 0.09, 0.1), (0.182, 0.096, 0.108), gap, 0.006),
        ]
        fields = gmsh.model.mesh.field
        keys = ("XMin", "YMin", "ZMin", "XMax", "YMax", "ZMax", "VIn", "VOut", "Thickness")
        for j, (lo, hi, size, margin) in enumerate(boxes, start=1):
            fields.add("Box", j)
            for key, val in zip(keys, (*lo, *hi, size, air, margin)):
                fields.setNumber(j, key, val)
        fields.add("Min", 10)
        fields.setNumbers(10, "FieldsList", [1, 2, 3])
        fields.setAsBackgroundMesh(10)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize("", niter=10)
        gmsh.model.mesh.optimize("Netgen", niter=3)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def chips(leads):
    """Place each resistor centrally between the two parallel paths on Yee."""
    for a, b in zip(leads[::2], leads[1::2], strict=True):
        if a["material_id"] != b["material_id"]:
            raise ValueError("Expected pairs of parallel resistor edges")
        p1, p2 = (tuple(np.mean([a[k], b[k]], axis=0)) for k in ("p1", "p2"))
        yield a["material_id"][:2], p1, p2


def dgtd_model(path, sizes):
    """Use one two-point terminal per physical chip and an open receiver gap."""
    import gprMax as g

    objects = antenna()
    make_mesh(path, sizes, objects)
    scene = g.Scene()
    scene.add(g.OMPThreads(n=2))
    scene.add(g.TimeWindow(time=STOP))
    region = g.DGTDDomain(p1=DOMAIN)
    region.add(g.PMLThickness(thickness_m=0.010))
    region.add(g.DGTDSolver(field_order=1, time_integrator="lts-ab3", receiver_trace="average"))
    for circuit, resistance in OHMS.items():
        region.add(g.RationalNetwork(id=circuit, conductance=1 / resistance))
    region.add(g.Waveform(wave_type="gaussian", amp=0, freq=0.978e9, id="zero"))
    leads = []
    for i, obj in enumerate(objects):
        d = obj.kwargs
        if isinstance(obj, g.Edge):
            if d["material_id"] == "pec":
                # The four ideal links impose zero voltage along the original lines.
                region.add(g.VoltageSource(
                    p1=d["p1"], p2=d["p2"], resistance=0, waveform_id="zero", id=f"link{i}",
                ))
            else:
                leads.append(d)
        elif isinstance(obj, g.VoltageSource):
            end = tuple(np.add(d["p1"], (0, DL, 0)))
            region.add(g.VoltageSource(**(d | {"p2": end, "id": "port1"})))
        elif isinstance(obj, g.Rx):
            end = tuple(np.add(d["p1"], (0, DL, 0)))
            region.add(g.RationalNetwork(id="open"))
            region.add(g.NetworkTerminal(p1=d["p1"], p2=end, network_id="open", id="rxbowtie"))
            region.add(g.NetworkPort(terminal_id="rxbowtie"))
        elif isinstance(obj, g.Waveform) or (isinstance(obj, g.Material) and "res" not in d["id"]):
            region.add(obj)

    for i, (circuit, p1, p2) in enumerate(chips(leads)):
        region.add(g.NetworkTerminal(p1=p1, p2=p2, network_id=circuit, id=f"R{i}"))
    region.add(g.Rx((0.179, 0.093, 0.096), id="below_skid", outputs=["Ey"]))
    region.add(g.GmshGeometry(path))
    scene.add(region)
    return scene


def tx_faces(mesh):
    """Select the Tx cavity rim and both PEC sheets on the underside of the board."""
    vertices = mesh["vertices"][:] * 1000
    faces = vertices[mesh["tri"][:]]
    plane = faces[np.all(np.isclose(faces[:, :, 2], 106), axis=1), :, :2]
    tx = plane[np.all(abs(plane.mean(axis=1) - (103, 93.5)) < 31, axis=1)]
    inside = np.all(abs(tx.mean(axis=1) - (103, 93.5)) < 30, axis=1)
    area = np.sum(abs(np.linalg.det(tx[inside, 1:] - tx[inside, :1]))) / 2
    if not np.isclose(area, 1300):
        raise ValueError("The Tx sheets should cover 1300 square millimetres")
    return tx, np.count_nonzero(inside)


def read_yee_board(board):
    """Read the active x and y edges, chip resistors and source in the Tx cavity."""
    names = [name.decode().split("_", 2)[2] for name in board["material_keys"][:]]
    ids = board["ID"][:2, :63, :63, 1]
    return {
        "pec": ids == names.index("pec"),
        "resistors": np.isin(ids[1], [names.index("txreslower"), names.index("txresupper")]),
        "source": ids[1] == next(i for i, name in enumerate(names) if "VoltageSource" in name),
    }


def read_traces(folder):
    """Use the recorded electric-field times within both solvers' observation windows."""
    import h5py

    with h5py.File(folder / "board.h5") as board:
        data = read_yee_board(board)
    leads = [o.kwargs for o in antenna() if o.kwargs.get("material_id", "").startswith("txres")]
    data["chips_mm"] = 1000 * np.array([[a[:2], b[:2]] for _, a, b in chips(leads)])
    for name in CASES:
        with h5py.File(folder / f"{name}.h5") as out:
            dg = name in MESHES
            # The generator and terminal share a clock within each run. Take
            # their peaks on that clock, including Yee's half-step offset.
            feed = out["ports/port1"]
            volts = feed["Vtotal"][:]
            amps = (feed["Vgenerator"][:] - volts) / feed.attrs["ReferenceImpedance"]
            data[name + "_peak_feed_v"] = volts.max()
            data[name + "_peak_current_a"] = amps.max()
            air = out["rxs/rx1" if dg else "rxs/rx2"]
            field = air["Ey"]
            t = field.attrs["TimeSampleOffset"] + np.arange(field.size) * field.attrs["SampleInterval"]
            if air.attrs["Name"] != "below_skid":
                raise ValueError("Expected a probe below the skid")
            if dg:
                port = out["ports/rxbowtie"]
                np.testing.assert_allclose(port["time"][:], t, atol=1e-22)
                np.testing.assert_allclose(port["Inetwork"][:], 0, atol=1e-22)
                gap = -port["Vtotal"][:] / port.attrs["GapLength"]
                faces, count = tx_faces(out["dgtd"])
                data[name + "_tetrahedra"] = out["dgtd"].attrs["tetrahedra"]
                data[name + "_tx_triangles"] = count
                if name == "fine":
                    data["tx_faces_mm"] = faces
                    data["links_mm"] = 1000 * np.array([
                        [p.attrs["P1"][:2], p.attrs["P2"][:2]]
                        for key, p in out["ports"].items()
                        if key.startswith("link") and p.attrs["Position"][0] < 0.14
                    ])
                    data["gap_mm"] = 1000 * np.array([feed.attrs["P1"][:2], feed.attrs["P2"][:2]])
            else:
                gap = out["rxs/rx1/Ey"][:]
                if name == "fdtd":
                    data["time_s"] = t[t <= STOP]
            common = data["time_s"]
            if t[0] > common[0] or t[-1] < common[-1] or not np.isfinite([gap, field[:]]).all():
                raise ValueError(f"Incomplete receiver record in {name}")
            data[name + "_ey_v_per_m"] = np.stack([np.interp(common, t, x) for x in (gap, field[:])])
    data["receivers"] = np.array(["rxbowtie", "below_skid"])
    np.savez_compressed(folder / "mala_1200.npz", **data)
    return data


INK, ORANGE, TEAL = "#193e59", "#bf5014", "#007973"


def plot_geometry(folder, data):
    """Display the actual Yee edges and fitted triangular faces at z = 106 mm."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D

    fig, (yee, dg) = plt.subplots(1, 2, figsize=(9.4, 5.95), sharey=True, layout="constrained")

    def edges(mask, axis):
        start = np.argwhere(mask) + (72, 62)
        return np.stack([start, start + np.eye(2)[axis]], axis=1)

    for i, mask in enumerate(data["pec"]):
        line = edges(mask[:-1] if i == 0 else mask[:, :-1], i)
        yee.add_collection(LineCollection(line, colors=INK, linewidths=0.62))
    dg.add_collection(PolyCollection(data["tx_faces_mm"], fc="#e4edf2", ec=INK, lw=0.64))
    dg.add_collection(LineCollection(data["links_mm"], colors=INK, linewidths=1.8))
    for ax, title, paths, gap in (
        (yee, "FDTD  ·  1 mm Yee edges", edges(data["resistors"], 1), edges(data["source"], 1)),
        (dg, "DGTD  ·  fitted PEC faces", data["chips_mm"], [data["gap_mm"]]),
    ):
        ax.add_collection(LineCollection(paths, colors=TEAL, linewidths=2.0))
        ax.add_collection(LineCollection(gap, colors=ORANGE, linewidths=3.0))
        ax.set(aspect="equal", xlim=(71, 135), ylim=(61, 126), xlabel="x (mm)")
        ax.set_title(title, loc="left", weight="bold", color=INK)
        ax.spines[["top", "right"]].set_visible(False)
    yee.set_ylabel("y (mm)")
    handles = [Line2D([], [], color=c, lw=2.4) for c in (INK, TEAL, ORANGE)]
    fig.legend(handles, ["PEC", "Chip resistor", "1 mm feed gap"],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(folder / "mala_1200_geometry.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def compare(folder, data):
    """Report full-record differences and plot the unscaled receiver signals."""
    import matplotlib.pyplot as plt

    signals = {name: data[name + "_ey_v_per_m"] for name in CASES}
    for name in MESHES:
        n = data[name + "_tetrahedra"]
        m = data[name + "_tx_triangles"]
        print(f"{name:6}  {n:7,} tetrahedra   {m:,} PEC triangles on the Tx bowtie")
    print("Positive peaks     Feed (V)    Current (mA)    Bowtie (V/m)   Air (mV/m)")
    for name in CASES:
        voltage = data[name + "_peak_feed_v"]
        current = 1000 * data[name + "_peak_current_a"]
        rx, air = signals[name].max(axis=1)
        print(f"{name:7}           {voltage:8.5f}      {current:8.5f}       {rx:8.4f}      {air * 1000:8.3f}")
    print("Relative L2 differences (%) with the second trace as the reference")
    print("Trace pair                  Bowtie        Air")
    for first, second in (("matched", "fdtd"), ("coarse", "fine"), ("fine", "matched"), ("fine", "fdtd")):
        difference = np.linalg.norm(signals[first] - signals[second], axis=1)
        rx, air = 100 * difference / np.linalg.norm(signals[second], axis=1)
        print(f"{first:>7} vs {second:7}      {rx:9.4f}  {air:9.4f}")

    plot_geometry(folder, data)
    fig, axes = plt.subplots(
        2, 2, figsize=(10.4, 5.8), sharex=True, height_ratios=[1.75, 1], layout="constrained",
    )
    t = 1e9 * data["time_s"]
    for channel, (title, scale) in enumerate((("Receiving bowtie", 1), ("Air, 4 mm below the skid", 1000))):
        top, bottom = axes[:, channel]
        yee, control, coarse, fine = (signals[name][channel] for name in CASES)
        top.plot(t, scale * yee, color=INK, lw=2.2, label="FDTD")
        top.plot(t, scale * control, color="#7494aa", lw=1.45, ls="--", label="FDTD, nominal loads")
        top.plot(t, scale * coarse, color=TEAL, lw=1.5, ls="--", label="DGTD, coarse")
        top.plot(t, scale * fine, color=ORANGE, lw=1.65, label="DGTD, fine")
        top.set_title(title, loc="left", weight="bold", color=INK)
        top.set_ylabel(r"$E_y$ (V/m)" if scale == 1 else r"$E_y$ (mV/m)")
        bottom.plot(t, 1e3 * (control - yee), color=INK, lw=1.3, label="FDTD, nominal − original")
        bottom.plot(t, 1e3 * (fine - coarse), color=ORANGE, lw=1.55, label="DGTD, fine − coarse")
        bottom.set(xlabel="Time (ns)", ylabel=r"$\Delta E_y$ (mV/m)")
        for ax in (top, bottom):
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(np.arange(7))
            ax.set_xlim(0, 6)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(folder / "mala_1200.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("mala_1200_comparison"))
    parser.add_argument("--gpu", type=int, help="CUDA device index. The default is CPU.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", choices=CASES, help="Run only one case without plotting.")
    mode.add_argument("--plot-only", action="store_true", help="Reuse the HDF5 files.")
    mode.add_argument("--data", type=Path, help="Plot an existing NPZ archive.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.data:
        with np.load(args.data) as data:
            compare(args.output, data)
        return
    if not args.plot_only:
        import gprMax as g

        for name in ([args.case] if args.case else CASES):
            path = args.output / name
            if name in MESHES:
                model = dgtd_model(path.with_suffix(".msh"), MESHES[name])
            else:
                model = yee_model(name == "matched")
            g.run(
                scenes=[model], outputfile=path, cpu_precision="double", gpu_precision="double",
                gpu=None if args.gpu is None else [args.gpu], hide_progress_bars=True,
            )
    if args.case is None:
        compare(args.output, read_traces(args.output))


if __name__ == "__main__":
    main()
