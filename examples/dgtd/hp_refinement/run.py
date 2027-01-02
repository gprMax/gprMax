"""Compare the same GPR experiment with mesh-only and joint hp refinement."""

import argparse
import json
import sys
from functools import partial
from math import inf
from pathlib import Path
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

import gprMax as g
from examples.dgtd.hp_refinement.plotting import draw_times, order_colours, shot_times

# At 14 elements per wavelength P5 already requests 5.6×. Give the P6
# trial room to grow without requesting the full 7× at patch edges.
LARGE_FACTOR = 6.1


def scene(pipe, hp, threads):
    model = g.Scene()
    model.add(g.TimeWindow(time=2.5e-9))
    model.add(g.DomainMode(mode="TM"))
    model.add(g.OMPThreads(n=threads))
    domain = g.DGTDDomain((0, 0, 0), (0.32, 0.26, inf))
    domain.add(
        g.DGTDMesh(
            max_frequency=2e9,
            geometry_order=1,
            elements_per_wavelength=14,
            interface_factor=1,
            growth_rate=1.85,
            feed_refinement=False,
        )
    )
    refinement = g.DGTDMeshRefinement(
        pilot_preset="fine", max_work_ratio=6, target_size=0.002, hp_refinement=hp
    )
    domain.add(
        g.DGTDSolver(
            field_order=2, time_integrator="lts-ab3", mesh_refinement=refinement
        )
    )
    # A finite PEC test box. Subtract a second shot without the pipe.
    domain.add(g.PMLThickness(thickness=0))
    domain.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
    domain.add(g.Box(p1=(0, 0, 0), p2=(0.32, 0.14, inf), material_id="soil"))
    if pipe:
        domain.add(
            g.Cylinder(
                p1=(0.16, 0.07, 0), p2=(0.16, 0.07, inf), r=0.016, material_id="pec"
            )
        )
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    domain.add(
        g.HertzianDipole(p1=(0.13, 0.16, inf), polarisation="z", waveform_id="pulse")
    )
    domain.add(g.Rx(p1=(0.19, 0.16, inf), outputs=["Ez"]))
    model.add(domain)
    return model


def read(path, elapsed):
    with h5py.File(path.with_suffix(".h5")) as f:
        dg = f["dgtd"]
        step = dg["mesh_refinement/pass_1"].attrs
        trace = f["rxs/rx1/Ez"][:]
        if not np.isfinite(trace).all():
            raise ValueError(f"Nonfinite trace in {path}")
        tri = dg["tri"][:]
        orders = dg["hp/orders"][:] if "hp" in dg else np.full(len(tri), 2)
        groups = dg["tri_group"][:]
        counts = {}
        for i, name in enumerate(dg["tri_names"].asstr()[:]):
            values, numbers = np.unique(orders[groups == i], return_counts=True)
            counts[name] = {f"P{p}": int(n) for p, n in zip(values, numbers)}
        stats = {
            "backend": dg.attrs["backend"],
            "triangles": len(tri),
            "orders": counts,
            "dt": float(dg.attrs["dt"]),
            "integration_dt": float(dg.attrs["integration_dt"]),
            "samples": len(trace),
            "mesh": dg.attrs["mesh_sha256"],
            "loop_s": float(dg.attrs["time_loop_seconds"]),
            "total_s": elapsed,
            "refinement_s": float(dg["mesh_refinement"].attrs["elapsed_seconds"]),
        }
        if "hp_reason" in step:
            stats.update(
                decision=step["hp_reason"],
                reference=step["hp_reference_mesh_sha256"],
                calibration=step.get("hp_calibration", "no feasible candidate"),
                calibration_s=float(step.get("hp_calibration_seconds", 0)),
            )
            if "hp_order_ceiling" in step:
                stats["selected_ceiling"] = int(step["hp_order_ceiling"])
            stats["trial_orders"] = {
                name.split("_")[1].upper(): values[:].tolist()
                for name, values in dg["mesh_refinement/pass_1"].items()
                if name.endswith("_order_counts")
            }
            for key in step:
                if key.startswith("hp_") and key.endswith(
                    (
                        "_time_ratio",
                        "_work_ratio",
                        "_element_seconds",
                        "_replacement_ratio",
                        "_break_even_ratio",
                    )
                ):
                    stats[key] = float(step[key])
                elif key.startswith("hp_p") and key.endswith(
                    (
                        "_eligible",
                        "_wavelength_violations",
                        "_reduced_targets",
                        "_retained_patch_cells",
                        "_promoted_cells",
                        "_footprint_limited",
                        "_mixed_faces",
                        "_max_degree_jump",
                    )
                ):
                    stats[key] = int(step[key])
                elif key.startswith("hp_p") and key.endswith("_reason"):
                    stats[key] = str(step[key])
        return stats, trace, (dg["vertices"][:, :2], tri, orders)


def relative_error(reference, trial):
    norm = np.linalg.norm(reference)
    if norm == 0:
        raise ValueError("The reference signal is zero")
    return float(np.linalg.norm(trial - reference) / norm)


def solve_trials(args, target, make_scene, policies):
    """Run each policy end to end against one common mesh-only solve."""
    stats, signals, meshes = {}, {}, []
    for method, policy in {"mesh": False, **policies}.items():
        path = args.output / f"{target}_{method}"
        model = make_scene(target != "background", policy, args.threads)
        start = perf_counter()
        g.run(
            scenes=[model],
            outputfile=path,
            hide_progress_bars=True,
            log_level=40,
            gpu=None if args.gpu is None else [args.gpu],
            metal=args.metal or None,
        )
        shot, trace, mesh = read(path, perf_counter() - start)
        if method != "mesh":
            base = stats["mesh"]
            if shot["reference"] != base["mesh"] or any(
                base[k] != shot[k]
                for k in ("backend", "dt", "integration_dt", "samples")
            ):
                raise ValueError(
                    f"Unmatched mesh reference or sampling clock for {path.name}"
                )
        stats[method], signals[method] = shot, trace
        meshes.append(mesh)
        print(
            f"{path.name}: {shot['triangles']} triangles, {shot['loop_s']:.2f} s loop, "
            f"{shot['total_s']:.2f} s total",
            flush=True,
        )
    return stats, signals, meshes


def solve_pair(args, target, make_scene):
    hp = g.DGTDHPRefinement(
        max_order=args.max_order,
        max_coarsening_factor=(
            LARGE_FACTOR
            if args.box == "large"
            else g.DGTDHPRefinement.max_coarsening_factor
        ),
        calibration=args.calibration,
        retry_wavelength=args.retry_wavelength,
    )
    stats, signals, meshes = solve_trials(args, target, make_scene, {"joint": hp})
    stats["relative_l2"] = relative_error(signals["mesh"], signals["joint"])
    return stats, signals, meshes


def compare_orders(args, make_scene):
    """Compare independent search ceilings, including the cost of each search."""
    policies = {
        f"P{p}": g.DGTDHPRefinement(
            max_order=p,
            max_coarsening_factor=LARGE_FACTOR,
            calibration=args.calibration,
            retry_wavelength=args.retry_wavelength,
            save_trial_meshes=p == 6,
        )
        for p in range(3, 7)
    }
    shots, traces, meshes = solve_trials(args, "targets", make_scene, policies)
    report_orders(args, shots, traces, meshes)


def report_orders(args, shots, traces, meshes):
    """Pair the candidate plots with timing and traces from the selected solves."""
    from examples.dgtd.hp_refinement import silhouettes

    # The widest search includes all lower trials, even when they lose.
    trials = {}
    with h5py.File(args.output / "targets_P6.h5") as f:
        step = f["dgtd/mesh_refinement/pass_1"]
        for p in range(3, 7):
            if f"hp_p{p}_corners" in step:
                trials[p] = step[f"hp_p{p}_corners"][:], step[f"hp_p{p}_orders"][:]
    base = shots["mesh"]
    ns = np.arange(base["samples"]) * base["dt"] * 1e9
    for name, mesh in zip(shots, meshes, strict=True):
        shot = shots[name]
        shot["highest_order"] = int(mesh[2].max())
        if name != "mesh":
            shot["relative_l2"] = relative_error(traces["mesh"], traces[name])
            shot["estimated_break_even_ns"] = silhouettes.break_even_ns(base, shot)
    summary = {
        "box": args.box,
        "domain_cm": silhouettes.dimensions(args.box)[:2],
        "window_ns": float(ns[-1]),
        "threads": args.threads,
        "pilot_preset": args.pilot_preset,
        "max_orders": list(range(3, 7)),
        "max_coarsening_factor": LARGE_FACTOR,
        "retry_wavelength": args.retry_wavelength,
        "calibration": args.calibration,
        "fastest_loop": min(shots, key=lambda k: shots[k]["loop_s"]),
        "fastest_total": min(shots, key=lambda k: shots[k]["total_s"]),
    }
    print(json.dumps(summary, indent=2))
    results = {
        "targets": shots,
        "comparison": summary,
        "trials": {
            f"P{p}": silhouettes.trial_metrics(corners, orders, p, args.box)
            for p, (corners, orders) in trials.items()
        },
    }
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savetxt(
        args.output / "receiver.csv",
        np.column_stack([ns, *traces.values()]),
        delimiter=",",
        header="time_ns," + ",".join(f"{name}_Ez_V_per_m" for name in traces),
        comments="",
    )
    silhouettes.plot_orders(args.output, trials, results)


def compare(args, target_name, make_scene, render):
    folder = args.output
    targets, traces, meshes = solve_pair(args, target_name, make_scene)
    background, reference, _ = solve_pair(args, "background", make_scene)
    results = {target_name: targets, "background": background}

    # The two geometries can have different clocks. Only resample the background.
    def clock(target):
        stats = results[target]["mesh"]
        return np.arange(stats["samples"]) * stats["dt"]

    t, bg = clock(target_name), clock("background")
    common = t <= bg[-1]
    echo = []
    for method in ("mesh", "joint"):
        baseline = CubicSpline(bg, reference[method], extrapolate=False)
        echo.append(traces[method][common] - baseline(t[common]))
    ns = t[common] * 1e9
    summary = {
        "threads": args.threads,
        "max_order": args.max_order,
        "retry_wavelength": args.retry_wavelength,
        "echo_relative_l2": relative_error(*echo),
        "peak_ns": [float(ns[np.argmax(np.abs(y))]) for y in echo],
    }
    for key, (base, joint) in shot_times(results, target_name).items():
        summary[key + "_saved_percent"] = 100 * (1 - joint / base)
    results["comparison"] = summary
    print(json.dumps(summary, indent=2))
    (folder / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savetxt(
        folder / "echo.csv",
        np.column_stack([ns, *echo]),
        delimiter=",",
        header="time_ns,mesh_Ez_V_per_m,joint_Ez_V_per_m",
        comments="",
    )
    render(folder, meshes, ns, echo, results)


def plot(folder, meshes, ns, echo, results):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(11, 7.5), layout="constrained")
    axes = fig.subplots(2, 2, gridspec_kw={"height_ratios": [1.5, 1]})
    colors = order_colours()
    for ax, (vertices, tri, orders), label in zip(
        axes[0], meshes, ["Mesh only", "Joint hp"]
    ):
        x, y = vertices.T * 100
        ax.tripcolor(
            x,
            y,
            tri,
            facecolors=orders,
            cmap=ListedColormap(colors),
            vmin=1.5,
            vmax=6.5,
            edgecolors="#0a17338f",
            linewidth=0.18,
        )
        ax.axhline(14, color="#243942", lw=1)
        for x, tag, marker in ((13, "Tx", "^"), (19, "Rx", "o")):
            ax.scatter(
                x,
                16,
                s=50,
                marker=marker,
                color="#122139",
                edgecolor="white",
                zorder=4,
            )
            ax.text(x, 16.7, tag, color="white", fontsize=9, ha="center", weight="bold")
        ax.set(
            aspect="equal",
            xlabel="Position (cm)",
            ylabel="Height (cm)",
            title=f"{label}   ·   {len(tri):,} triangles",
        )
    axes[0, 1].legend(
        handles=[
            Patch(facecolor=colors[p - 2], label=f"P{p}")
            for p in np.unique(meshes[1][2])
        ],
        loc="upper right",
        ncol=3,
        framealpha=0.95,
    )
    ax = axes[1, 0]
    ax.plot(ns, echo[0], color="#204b70", lw=2.5, label="Mesh only")
    ax.plot(ns, echo[1], color="#d46b1f", lw=1.6, ls="--", label="Joint hp")
    error = results["comparison"]["echo_relative_l2"]
    ax.set(
        title=f"Pipe echo   ·   relative L² difference {error:.4%}",
        xlabel="Time (ns)",
        ylabel="Background-subtracted Ez (V/m)",
    )
    ax.legend(frameon=False)
    draw_times(axes[1, 1], shot_times(results, "pipe"), "Pipe and background runs")
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("pipe", "silhouettes", "runtime", "orders", "volume"),
        default="pipe",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--window-ns",
        type=float,
        help="Recording length in ns (runtime defaults to 54, orders to 27)",
    )
    boxes = parser.add_mutually_exclusive_group()
    boxes.add_argument(
        "--extended",
        dest="box",
        action="store_const",
        const="extended",
        help="Use the 180 × 90 cm box",
    )
    boxes.add_argument(
        "--large",
        dest="box",
        action="store_const",
        const="large",
        help="Use the 240 × 120 cm box (default for orders)",
    )
    parser.add_argument(
        "--pilot-preset",
        choices=(*g.DGTDMesh.presets, "production"),
        help="Pilot mesh (extra_fine for the large box, fine otherwise)",
    )
    parser.add_argument(
        "--retry-wavelength",
        action=argparse.BooleanOptionalAction,
        help="Retry a failed wavelength check once (enabled by default for orders)",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--max-order",
        type=int,
        choices=range(3, 7),
        help="Search ceiling (default P4)",
    )
    parser.add_argument(
        "--calibration",
        choices=("auto", "refresh", "off"),
        help="Backend timing (refresh for orders, auto otherwise)",
    )
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--gpu", type=int)
    backend.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    if args.case not in ("runtime", "orders") and any(
        v is not None for v in (args.window_ns, args.box, args.pilot_preset)
    ):
        parser.error(
            "Recording, domain and pilot options require --case runtime or orders"
        )
    if args.case == "orders" and args.max_order is not None:
        parser.error("--case orders already compares all four order caps")
    sweep = args.case == "orders"
    if args.retry_wavelength is None:
        args.retry_wavelength = sweep
    args.calibration = args.calibration or ("refresh" if sweep else "auto")
    if args.max_order is None:
        args.max_order = g.DGTDHPRefinement().max_order
    if args.output is None:
        args.output = Path(
            "runs/dgtd_hp_refinement"
            if args.case == "pipe"
            else f"runs/dgtd_hp_{args.case}"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.case == "volume":
        from examples.dgtd.hp_refinement import volume

        policy = g.DGTDHPRefinement(
            max_order=args.max_order,
            calibration=args.calibration,
            retry_wavelength=args.retry_wavelength,
        )
        result = volume.solve(
            args.output, policy, gpu=args.gpu, metal=args.metal, threads=args.threads
        )
        print(json.dumps(result, indent=2))
        volume.plot(args.output, result)
    elif args.case == "pipe":
        compare(args, "pipe", scene, plot)
    else:
        from examples.dgtd.hp_refinement import silhouettes

        if args.case == "silhouettes":
            compare(args, "targets", silhouettes.scene, silhouettes.plot)
        else:
            args.box = args.box or ("large" if sweep else "standard")
            args.pilot_preset = args.pilot_preset or (
                "extra_fine" if args.box == "large" else "fine"
            )
            window = (
                args.window_ns if args.window_ns is not None else (27 if sweep else 54)
            )
            if not np.isfinite(window) or window <= 0:
                parser.error("--window-ns must be positive and finite")
            build = partial(
                silhouettes.scene,
                window_ns=window,
                box=args.box,
                pilot_preset=args.pilot_preset,
            )
            if sweep:
                compare_orders(args, build)
            else:
                silhouettes.runtime(args, *solve_pair(args, "targets", build))
