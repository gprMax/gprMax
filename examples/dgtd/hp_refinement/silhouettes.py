"""GPR mesh comparison with three idealised buried silhouettes in uniform soil."""

import json
from math import inf

import numpy as np

import gprMax as g
from examples.dgtd.hp_refinement.plotting import draw_times, order_colours, shot_times

# Geometry in centimetres. Each layer gives its height and bottom and top
# half-widths. These are solid PEC outlines without internal components.
WIDTH, HEIGHT, SURFACE = 120, 64, 42
TX, RX, ANTENNA_Y = 54, 66, 46
TARGETS = (
    (24, 21, ((4, 7, 7), (2, 7, 5), (1.5, 3, 3))),
    (60, 28, ((1.5, 6, 8), (3, 8, 8), (1.5, 8, 6), (1, 4, 4))),
    (95, 14, ((5, 6, 6), (1.5, 7.5, 7.5), (2, 5, 3))),
)


def add_target(domain, center, base, layers):
    def point(x, y):
        return (x / 100, y / 100, inf)

    y = base
    for height, lower, upper in layers:
        half = min(lower, upper)
        domain.add(
            g.Box(
                p1=((center - half) / 100, y / 100, 0),
                p2=point(center + half, y + height),
                material_id="pec",
            )
        )
        if lower != upper:
            for side in (-1, 1):
                domain.add(
                    g.Triangle(
                        p1=point(center + side * lower, y),
                        p2=point(center + side * upper, y + height),
                        p3=point(
                            center + side * half, y + height if upper > lower else y
                        ),
                        thickness=inf,
                        material_id="pec",
                    )
                )
        y += height


def dimensions(box):
    # Add equal margins on both sides and extra air and soil. The antenna
    # offset, burial depths and dimensions of each target stay unchanged.
    dx, dy, extra_air = {
        "standard": (0, 0, 0),
        "extended": (30, 16, 10),
        "large": (60, 36, 20),
    }[box]
    width = WIDTH + 2 * dx
    height = HEIGHT + dy + extra_air
    return width, height, dx, dy


def scene(present, hp, threads, *, window_ns=9, box="standard", pilot_preset="fine"):
    width, height, dx, dy = dimensions(box)
    model = g.Scene()
    model.add(g.TimeWindow(time=window_ns / 1e9))
    model.add(g.DomainMode(mode="TM"))
    model.add(g.OMPThreads(n=threads))
    domain = g.DGTDDomain((0, 0, 0), (width / 100, height / 100, inf))
    domain.add(
        g.DGTDMesh(
            max_frequency=0.9e9,
            geometry_order=1,
            elements_per_wavelength=14,
            interface_factor=1,
            growth_rate=1.85,
            feed_refinement=False,
        )
    )
    policy = g.DGTDMeshRefinement(
        pilot_preset=pilot_preset, max_work_ratio=6, target_size=0.005, hp_refinement=hp
    )
    domain.add(
        g.DGTDSolver(field_order=2, time_integrator="lts-ab3", mesh_refinement=policy)
    )
    domain.add(g.PMLThickness(thickness=0))
    domain.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
    domain.add(
        g.Box(
            p1=(0, 0, 0),
            p2=(width / 100, (SURFACE + dy) / 100, inf),
            material_id="soil",
        )
    )
    if present:
        for center, base, layers in TARGETS:
            add_target(domain, center + dx, base + dy, layers)
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=0.6e9, id="pulse"))
    domain.add(
        g.HertzianDipole(
            p1=((TX + dx) / 100, (ANTENNA_Y + dy) / 100, inf),
            polarisation="z",
            waveform_id="pulse",
        )
    )
    domain.add(g.Rx(p1=((RX + dx) / 100, (ANTENNA_Y + dy) / 100, inf), outputs=["Ez"]))
    model.add(domain)
    return model


def _outline(center, base, layers):
    """Return the outside of the same trapezoids used to cut the PEC voids."""
    half = []
    for height, lower, upper in layers:
        half.extend(((lower, base), (upper, base + height)))
        base += height
    return [(center + dx, y) for dx, y in half] + [
        (center - dx, y) for dx, y in reversed(half)
    ]


def _draw_mesh(ax, corners, orders, palette, title, box):
    from matplotlib.collections import PolyCollection

    ax.add_collection(
        PolyCollection(
            corners * 100,
            facecolors=palette[orders - 2],
            edgecolors=(0.04, 0.09, 0.2, 0.56),
            linewidths=0.19,
        )
    )
    ink = "#122139"
    width, height, dx, dy = dimensions(box)
    for center, base, layers in TARGETS:
        x, y = zip(*_outline(center + dx, base + dy, layers))
        ax.fill(x, y, facecolor=ink, edgecolor="white", linewidth=0.85)
    ax.axhline(SURFACE + dy, color=ink, lw=1.1)
    for x, label, marker in ((TX, "Tx", "^"), (RX, "Rx", "o")):
        ax.scatter(
            x + dx,
            ANTENNA_Y + dy,
            s=53,
            marker=marker,
            color=ink,
            edgecolor="white",
            zorder=4,
        )
        ax.text(
            x + dx,
            ANTENNA_Y + dy + 3,
            label,
            ha="center",
            fontsize=9,
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.2},
        )
    for y, text in [(height - 5, "AIR"), (SURFACE + dy - 5, "SOIL")]:
        ax.text(
            2,
            y,
            text,
            va="center",
            color=ink,
            weight="bold",
            fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2.5},
        )
    ax.set(
        xlim=(0, width),
        ylim=(0, height),
        aspect="equal",
        xlabel="Position (cm)",
        ylabel="Height (cm)",
    )
    ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=10)
    ax.set_title(f"{len(orders):,} triangles", loc="right", fontsize=11, pad=10)


def plot(folder, meshes, ns, echo, results):
    """Compare the final meshes and the target echo at the same sampling clock."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    base, joint = (results["targets"][name] for name in ("mesh", "joint"))
    degrees, counts = np.unique(meshes[1][2], return_counts=True)
    palette = order_colours()
    fig, axes = plt.subplots(
        2, 2, figsize=(15.6, 9.1), gridspec_kw={"height_ratios": [1.5, 1]}
    )
    fig.subplots_adjust(
        left=0.065, right=0.975, bottom=0.085, top=0.82, wspace=0.16, hspace=0.43
    )
    ink = "#132439"
    fig.text(
        0.065,
        0.941,
        "GPR   /   Three buried targets",
        weight="bold",
        fontsize=20,
        color=ink,
    )
    reduction = 1 - joint["triangles"] / base["triangles"]
    fig.text(
        0.065,
        0.902,
        f"{reduction:.1%} fewer triangles    ·    "
        f"{joint['samples']:,} samples    ·    {joint['dt'] * 1e12:.4f} ps per sample",
        color="#43546a",
        fontsize=11,
    )
    handles = [
        Patch(facecolor=palette[p - 2], label=f"P{p}  {n:,}")
        for p, n in zip(degrees, counts)
    ]
    handles.append(Patch(facecolor=ink, label="PEC target"))
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=len(handles),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.963),
        handlelength=1.3,
        columnspacing=1.4,
        fontsize=10,
        title="Joint mesh   /   triangles by field order",
        title_fontsize=11,
    )
    for ax, mesh, label in zip(axes[0], meshes, ("Mesh only", "Joint hp refinement")):
        vertices, triangles, orders = mesh
        _draw_mesh(
            ax,
            vertices[triangles],
            orders,
            palette,
            label,
            results["comparison"].get("box", "standard"),
        )

    ax = axes[1, 0]
    subtracted = "echo_relative_l2" in results["comparison"]
    error = results["comparison"].get(
        "echo_relative_l2", results["targets"]["relative_l2"]
    )
    ax.set_title(
        "Background-subtracted echo" if subtracted else "Receiver trace",
        loc="left",
        weight="bold",
        fontsize=12,
        pad=10,
    )
    ax.set_title(f"L² difference  {error:.5%}", loc="right", fontsize=10, pad=10)
    ax.plot(ns, echo[0], color="#23469b", label="Mesh only", lw=2.6)
    ax.plot(ns, echo[1], color="#c02743", label="Joint hp", lw=1.6, ls="--")
    ax.set(xlim=(0, ns[-1]), xlabel="Time (ns)", ylabel="Ez (V/m)")
    ax.legend(
        frameon=False, fontsize=10, loc="upper left" if subtracted else "upper right"
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde3ed", lw=0.7)

    times = shot_times(results, "targets")
    total, loop = times["total_s"], times["loop_s"]
    saved = 1 - total[1] / total[0]
    title = f"{abs(saved):.1%} {'less' if saved >= 0 else 'more'} total time"
    detail = "Target and background" if subtracted else joint["backend"]
    draw_times(
        axes[1, 1],
        times,
        title,
        f"{detail}    ·    {loop[0] / loop[1]:.2f}× stepping speed",
    )
    for ax in axes[1]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a7b4c7")
    fig.savefig(folder / "comparison.png", dpi=165)
    plt.close(fig)


def trial_metrics(corners, orders, cap, box):
    """Measure footprint by material and face-connected groups at the cap."""
    from scipy.sparse import csr_matrix, triu
    from scipy.sparse.csgraph import connected_components

    area = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) * 5e5
    surface = (SURFACE + dimensions(box)[3]) / 100
    soil = corners[:, :, 1].mean(axis=1) < surface
    stats = {}
    for material, mask in (("soil", soil), ("air", ~soil)):
        stats[material] = {
            f"P{p}": {
                "triangles": int(np.count_nonzero(mask & (orders == p))),
                "median_mm2": float(np.median(area[mask & (orders == p)])),
            }
            for p in np.unique(orders[mask])
        }

    # Corner coordinates come from the same conforming triangulation.
    # Sharing only a vertex does not connect two DG faces.
    cells = corners
    _, ids = np.unique(cells.reshape(-1, 2), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    edges = np.stack((ids, np.roll(ids, 1, axis=1)), axis=-1).reshape(-1, 2)
    _, columns = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    rows = np.repeat(np.arange(len(cells)), 3)
    incidence = csr_matrix(
        (np.ones(len(rows)), (rows, columns.ravel())),
        shape=(len(cells), int(columns.max(initial=-1)) + 1),
    )
    graph = incidence @ incidence.T
    faces = triu(graph, k=1, format="coo")
    degree = orders.astype(int)
    jumps = np.abs(degree[faces.row] - degree[faces.col])
    stats["shared_edges_by_degree_jump"] = np.bincount(jumps).tolist()
    high = orders == cap
    _, labels = connected_components(graph[high][:, high], directed=False)
    stats["cap_group_sizes"] = sorted(np.bincount(labels).tolist(), reverse=True)
    return stats


def plot_orders(folder, trials, results):
    """Show the proposed meshes above the costs of the selected plans."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    shots, summary = results["targets"], results["comparison"]
    base = shots["mesh"]
    palette = order_colours()
    ink = "#132439"
    fig, axes = plt.subplots(
        3, 2, figsize=(16, 12), gridspec_kw={"height_ratios": [1, 1, 0.64]}
    )
    fig.subplots_adjust(
        left=0.057, right=0.985, bottom=0.053, top=0.87, wspace=0.16, hspace=0.38
    )
    width, height = summary["domain_cm"]
    fig.text(
        0.057,
        0.946,
        "GPR   /   How high should the order go?",
        fontsize=21,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.057,
        0.914,
        f"{width} × {height} cm    ·    {summary['window_ns']:.1f} ns    ·    "
        f"{base['samples']:,} samples    ·    {base['dt'] * 1e12:.4f} ps per sample",
        fontsize=11,
        color="#43546a",
    )
    handles = [
        Patch(facecolor=color, label=f"P{p}") for p, color in enumerate(palette, 2)
    ]
    handles.append(Patch(facecolor=ink, label="PEC target"))
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=6,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.972),
        handlelength=1.3,
        columnspacing=1.3,
        fontsize=11,
        title="Field order on each candidate mesh",
        title_fontsize=11,
    )
    caps = summary["max_orders"]
    for ax, cap in zip(axes[:2].flat, caps, strict=True):
        if cap not in trials:
            reason = shots["P6"].get(f"hp_p{cap}_reason", "no eligible patch")
            ax.set_axis_off()
            ax.text(0.5, 0.55, f"P{cap} trial unavailable", ha="center", weight="bold")
            ax.text(0.5, 0.42, reason, ha="center")
            continue
        corners, orders = trials[cap]
        count = np.count_nonzero(orders == cap)
        title = f"P{cap} trial    ·    {count:,} at P{cap}"
        _draw_mesh(ax, corners, orders, palette, title, summary["box"])

    ax = axes[2, 0]
    ax.set_title(
        "Time per search and solve", loc="left", fontsize=13, weight="bold", pad=12
    )
    handles = [
        Patch(facecolor=ink, label="Time loop"),
        Patch(facecolor="#cbd6e7", label="Setup and I/O"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncol=2,
        frameon=False,
        handlelength=1.1,
        borderaxespad=0,
    )
    limit = max(shot["total_s"] for shot in shots.values())
    labels = ["Mesh only", *(f"Cap P{p}" for p in caps)]
    for row, shot in enumerate(shots.values()):
        loop, total = shot["loop_s"], shot["total_s"]
        ax.barh(row, loop, color=ink, height=0.68)
        ax.barh(row, total - loop, left=loop, color="#cbd6e7", height=0.68)
        if loop > 0.10 * limit:
            ax.text(
                loop / 2,
                row,
                f"{loop:.1f} s",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
        ax.text(total + 0.015 * limit, row, f"{total:.1f} s", va="center", color=ink)
    ax.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        ylim=(4.6, -0.6),
        xlim=(0, limit * 1.15),
        xlabel="Elapsed time (s)",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax = axes[2, 1]
    ax.set_axis_off()
    ax.set_title("Selected meshes", loc="left", fontsize=13, weight="bold", pad=12)
    ax.set_title(
        "Relative L² of receiver trace vs mesh only", loc="right", fontsize=10, pad=12
    )
    cells = []
    for label, shot in zip(labels, shots.values(), strict=True):
        error = f"{shot['relative_l2']:.4%}" if "relative_l2" in shot else "—"
        saved = 1 - shot["total_s"] / base["total_s"]
        cells.append(
            [
                label,
                f"P{shot['highest_order']}",
                f"{shot['triangles']:,}",
                f"{saved:.1%}" if shot is not base else "—",
                error,
            ]
        )
    table = ax.table(
        cellText=cells,
        colLabels=["Search", "Highest used", "Triangles", "Time saved", "L²"],
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#edf2f8" if row % 2 else "white")
        if row == 0:
            cell.set_facecolor(ink)
            cell.get_text().set_color("white")
    fig.savefig(folder / "comparison.png", dpi=165)
    plt.close(fig)


def break_even_ns(base, joint):
    """Estimate crossover for fixed setup and constant cost per sample interval."""
    saved = base["loop_s"] - joint["loop_s"]
    if saved <= 0:
        return None
    extra = (joint["total_s"] - joint["loop_s"]) - (base["total_s"] - base["loop_s"])
    return (base["samples"] - 1) * base["dt"] * 1e9 * max(extra, 0) / saved


def runtime(args, shots, signals, meshes):
    """Report the cost of one recording with targets present, including setup."""
    base, joint = shots["mesh"], shots["joint"]
    ns = np.arange(base["samples"]) * base["dt"] * 1e9
    width, height, _, _ = dimensions(args.box)
    summary = {
        "threads": args.threads,
        "max_order": args.max_order,
        "retry_wavelength": args.retry_wavelength,
        "box": args.box,
        "pilot_preset": args.pilot_preset,
        "domain_cm": [width, height],
        "window_ns": float(ns[-1]),
        "loop_s_saved_percent": 100 * (1 - joint["loop_s"] / base["loop_s"]),
        "total_s_saved_percent": 100 * (1 - joint["total_s"] / base["total_s"]),
        "estimated_break_even_ns": break_even_ns(base, joint),
    }
    results = {"targets": shots, "comparison": summary}
    print(json.dumps(summary, indent=2))
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    traces = signals["mesh"], signals["joint"]
    np.savetxt(
        args.output / "receiver.csv",
        np.column_stack([ns, *traces]),
        delimiter=",",
        header="time_ns,mesh_Ez_V_per_m,joint_Ez_V_per_m",
        comments="",
    )
    plot(args.output, meshes, ns, traces, results)
