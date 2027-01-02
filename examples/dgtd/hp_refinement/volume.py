"""Check the cost and three receiver traces of automatic tetrahedral refinement."""

import json
from itertools import combinations
from time import perf_counter

import h5py
import numpy as np

import gprMax as g
from examples.dgtd.hp_refinement.plotting import draw_times, order_colours


def scene(resolution, hp, *, large=False, threads=2):
    model = g.Scene()
    model.add(g.TimeWindow(time=0.63e-9))
    model.add(g.OMPThreads(n=threads))
    domain = g.DGTDDomain((0.0,) * 3, (0.100 if large else 0.065,) * 3)
    domain.add(
        g.DGTDMesh(
            max_frequency=4e9,
            geometry_order=1,
            elements_per_wavelength=resolution,
            interface_factor=1,
            growth_rate=1.85,
        )
    )
    policy = g.DGTDMeshRefinement(
        hp_refinement=hp,
        pilot_duration=0.45e-9 if large else 0.18e-9,
        pilot_preset="fine" if large else "coarse",
        indicator="gradient",
        max_work_ratio=6,
        target_size=0.001,
    )
    domain.add(g.DGTDSolver(time_integrator="lts-ab3", mesh_refinement=policy))
    domain.add(g.PMLThickness(thickness=0))
    domain.add(g.Waveform(wave_type="sine", amp=1, freq=1e9, id="pulse"))
    domain.add(g.HertzianDipole(p1=(0.031,) * 3, polarisation="z", waveform_id="pulse"))
    domain.add(g.Rx(p1=(0.04,) * 3))
    domain.add(g.Rx(p1=(0.052, 0.047, 0.039), outputs=["Ez"]))
    domain.add(g.Rx(p1=(0.048, 0.031, 0.031), outputs=["Ez"]))
    model.add(domain)
    return model


def compare(reference, joint):
    with h5py.File(reference) as a, h5py.File(joint) as b:
        base, selected = a["dgtd"].attrs, b["dgtd"].attrs
        step = b["dgtd/mesh_refinement/pass_1"]
        if step.attrs["hp_reference_mesh_sha256"] != base["mesh_sha256"]:
            raise ValueError("The 3D runs have different mesh-only references")
        for key in ("dt", "integration_dt", "backend"):
            if base[key] != selected[key]:
                raise ValueError(f"The 3D runs disagree on {key}")
        if a.attrs["Iterations"] != b.attrs["Iterations"]:
            raise ValueError("The 3D recordings have different lengths")
        errors = {}
        for name in a["rxs"]:
            x, y = (f[f"rxs/{name}/Ez"][:] for f in (a, b))
            if (
                x.shape != y.shape
                or not np.isfinite([x, y]).all()
                or not np.linalg.norm(x)
            ):
                raise ValueError(f"Invalid pair of Ez traces at {name}")
            errors[name] = float(np.linalg.norm(x - y) / np.linalg.norm(x))
        field, trial = (
            np.array([f[f"rxs/rx1/E{c}"][:] for c in "xyz"]) for f in (a, b)
        )
        if not np.isfinite([field, trial]).all():
            raise ValueError("Nonfinite electric field at rx1")
        hp = b.get("dgtd/hp")
        orders = (
            hp["orders"][:] if hp is not None else np.full(selected["tetrahedra"], 2)
        )
        degrees, counts = np.unique(orders, return_counts=True)
        metrics = {
            k: v.item() if isinstance(v, np.generic) else v
            for k, v in step.attrs.items()
            if k.startswith("hp_")
        }
        return {
            "backend": base["backend"],
            "storage": hp.attrs["storage"] if hp is not None else "uniform",
            "dt": float(base["dt"]),
            "integration_dt": float(base["integration_dt"]),
            "samples": len(a["rxs/rx1/Ez"]),
            "tetrahedra": [int(s["tetrahedra"]) for s in (base, selected)],
            "order_counts": {
                f"P{p}": int(n) for p, n in zip(degrees, counts, strict=True)
            },
            "loop_s": [float(s["time_loop_seconds"]) for s in (base, selected)],
            "relative_l2": errors,
            "rx1_vector_l2": float(
                np.linalg.norm(field - trial) / np.linalg.norm(field)
            ),
            "planner": metrics,
            "trial_counts": {
                k: v[:].tolist() for k, v in step.items() if k.endswith("_order_counts")
            },
        }


def solve(output, hp, *, gpu=None, metal=False, resolution=16, large=True, threads=2):
    """Run the same sources, probes and mesh pilot with and without hp."""
    output.mkdir(parents=True, exist_ok=True)
    elapsed = []
    for name, policy in (("mesh", False), ("joint", hp)):
        model = scene(resolution, policy, large=large, threads=threads)
        start = perf_counter()
        g.run(
            scenes=[model],
            outputfile=output / name,
            gpu=None if gpu is None else [gpu],
            metal=metal or None,
            hide_progress_bars=True,
            log_level=40,
        )
        elapsed.append(perf_counter() - start)
    result = compare(output / "mesh.h5", output / "joint.h5")
    result.update(resolution=resolution, side_mm=100 if large else 65, total_s=elapsed)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def section(corners):
    """Intersect tetrahedra with x = y, in distance along the diagonal and height."""
    signed = corners[:, :, 0] - corners[:, :, 1]
    signed[np.abs(signed) < np.ptp(corners) * 1e-12] = 0
    # Count a shared face lying in the plane from the negative side only.
    cut = (signed.min(1) < 0) & (signed.max(1) >= 0)
    polygons, cells = [], []
    edges = tuple(combinations(range(4), 2))
    for k in np.flatnonzero(cut):
        d, x = signed[k], corners[k]
        points = list(x[d == 0])
        for i, j in edges:
            if d[i] * d[j] < 0:
                points.append(x[i] + (x[j] - x[i]) * d[i] / (d[i] - d[j]))
        if len(points) < 3:
            continue
        uv = np.array([(np.sqrt(2) * x, z) for x, _, z in points])
        a, b = (uv - uv.mean(0)).T
        polygons.append(uv[np.argsort(np.arctan2(b, a))])
        cells.append(k)
    return polygons, np.asarray(cells, dtype=int)


def plot(output, result):
    """Show a true planar cut through both volume meshes and the two on-plane sites."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ink = "#152942"
    line = ("#204b70", "#d15c20")
    labels = ["Mesh only", "Joint hp"]
    fig, axes = plt.subplots(
        2, 2, figsize=(14, 9.6), gridspec_kw={"height_ratios": [1.72, 1]}
    )
    fig.subplots_adjust(
        left=0.075, right=0.965, bottom=0.095, top=0.80, hspace=0.42, wspace=0.22
    )
    fig.text(
        0.075, 0.944, "3D DGTD   /   Air cavity", fontsize=21, weight="bold", color=ink
    )
    fig.text(
        0.075,
        0.907,
        f"Diagonal section through the source and Rx1   ·   {result['side_mm']} mm cube"
        f"   ·   {result['backend']}   ·   {result['samples']:,} samples"
        f"   ·   {result['dt'] * 1e12:.4f} ps per sample",
        fontsize=12,
        color=ink,
    )
    meshes, traces = [], []
    for name in ("mesh", "joint"):
        with h5py.File(output / (name + ".h5")) as f:
            dg = f["dgtd"]
            tet = dg["tet"][:, :4]
            orders = dg["hp/orders"][:] if "hp" in dg else np.full(len(tet), 2)
            meshes.append((dg["vertices"][:][tet] * 1000, orders))
            traces.append(f["rxs/rx1/Ez"][:])
    degrees, counts = np.unique(meshes[1][1], return_counts=True)
    palette = order_colours()
    handles = [
        Patch(facecolor=palette[p - 2], label=f"P{p}  ·  {n:,}")
        for p, n in zip(degrees, counts, strict=True)
    ]
    for symbol, name in (("*", "Source"), ("o", "Rx1")):
        handles.append(
            Line2D(
                [], [], marker=symbol, color=ink, linestyle="none", label=name, ms=10
            )
        )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.07, 0.89),
        ncol=len(handles),
        frameon=False,
        fontsize=11,
    )
    side = result["side_mm"]
    for ax, label, (x, orders) in zip(axes[0], labels, meshes, strict=True):
        polygons, cells = section(x)
        ax.add_collection(
            PolyCollection(
                polygons,
                facecolors=palette[orders[cells] - 2],
                edgecolors=ink,
                linewidths=0.22,
            )
        )
        for mm, marker, size in ((31, "*", 165), (40, "o", 65)):
            ax.scatter(
                mm * np.sqrt(2),
                mm,
                marker=marker,
                s=size,
                c=ink,
                edgecolors="white",
                linewidths=1.1,
                zorder=3,
            )
        ax.set(
            xlim=(0, np.sqrt(2) * side),
            ylim=(0, side),
            aspect="equal",
            xlabel="Distance along the diagonal (mm)",
            ylabel="Height (mm)",
        )
        ax.set_title(label, loc="left", color=ink, weight="bold", pad=9)
        ax.set_title(f"{len(x):,} tetrahedra", loc="right", color=ink, pad=9)

    ax = axes[1, 0]
    ns = np.arange(result["samples"]) * result["dt"] * 1e9
    for i, trace in enumerate(traces):
        ax.plot(
            ns,
            trace,
            color=line[i],
            lw=(2.6, 1.6)[i],
            ls=("-", "--")[i],
            label=labels[i],
        )
    ax.set(xlim=(0, ns[-1]), xlabel="Time (ns)", ylabel="Ez (V/m)")
    ax.set_title("Rx1", loc="left", weight="bold", color=ink)
    ax.set_title(
        f"Relative L² difference  {result['relative_l2']['rx1']:.3%}",
        loc="right",
        color=ink,
    )
    ax.legend(frameon=False, ncol=2)
    draw_times(axes[1, 1], result, "Total runtime")
    for ax in axes[1]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
