"""Compare a buried conducting pipe echo after subtracting a target-free run."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver

CASES = (
    "reference",
    "check",
    "uniform2",
    "uniform",
    "h",
    "p_wide",
    "hp_wide",
    "p",
    "hp",
    "hp_floor",
    "hp_guard",
    "hp_roi",
    "uniform_band",
    "hp_band",
)
WINDOW = 2.6e-9
TIMES = np.linspace(0, WINDOW, 1301)
GATE = (TIMES >= 1.60e-9) & (TIMES <= 2.50e-9)


def antennas(centers):
    """Protect the 30 mm neighborhood of each antenna, independent of the pipe."""
    xy = centers[:, :2]
    return (np.linalg.norm(xy - [0.15, 0.18], axis=1) <= 0.03) | (
        np.linalg.norm(xy - [0.21, 0.18], axis=1) <= 0.03
    )


def scene(case, present):
    model = g.Scene()
    model.add(g.DomainMode(mode="TM"))
    model.add(g.TimeWindow(time=WINDOW))
    model.add(g.OMPThreads(n=2))
    domain = g.DGTDDomain((0, 0, 0), (0.36, 0.30, np.inf))
    base = case.split("_")[0]
    preset, max_size, degree = {
        "reference": ("normal", 0.028, 4),
        "check": ("coarse", 0.034, 4),
        "uniform_band": ("coarse", 0.034, 3),
        "hp_band": ("coarse", 0.034, 3),
        "uniform2": ("coarser", 0.04, 2),
    }.get(case, ("coarser", 0.04, 3))
    domain.add(g.DGTDMesh(preset, max_frequency=2e9, max_size=max_size, geometry_order=2))
    mesh = g.DGTDMeshRefinement(fraction=0.05, target_size=0.010, max_work_ratio=3)
    hp = _DegreePolicy(
        min_order=2 if case in ("p", "hp", "hp_floor") else 1,
        refine_fraction=0.35 if case in ("p", "hp") else 0.20,
        resolve_frequency={"hp_guard": 1.3e9, "hp_band": 1.5e9}.get(case),
        protect=antennas if case == "hp_roi" else None,
    )
    domain.add(
        OrderSolver(
            field_order=degree,
            time_integrator="lts-ab3",
            mesh_refinement=mesh if base in ("h", "hp") else False,
            hp_refinement=hp if base in ("p", "hp") else False,
        )
    )
    domain.add(g.PMLThickness(thickness_m=0.04))
    domain.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
    domain.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.16, np.inf), material_id="soil"))
    if present:
        pipe = (0.18, 0.08)
        domain.add(g.Cylinder(p1=(*pipe, 0), p2=(*pipe, np.inf), r=0.016, material_id="pec"))
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    domain.add(g.HertzianDipole((0.15, 0.18, np.inf), "z", "pulse"))
    domain.add(g.Rx(p1=(0.21, 0.18, np.inf), outputs=["Ez"]))
    model.add(domain)
    return model


def solve(path, case, present, gpu):
    start = perf_counter()
    g.run(
        scenes=[scene(case, present)],
        outputfile=path,
        cpu_precision="double",
        gpu_precision="double",
        gpu=[gpu] if gpu is not None else None,
        log_level=40,
        hide_progress_bars=True,
    )
    return perf_counter() - start


def measure(path, elapsed):
    with h5py.File(path) as f:
        group = f["dgtd"]
        field = f["rxs/rx1/Ez"][:]
        time = f.attrs["dt"] * np.arange(len(field))
        np.testing.assert_allclose(time[-1], WINDOW, atol=1e-21, rtol=0)
        if not np.isfinite(field).all() or not field.any():
            raise ValueError(f"Invalid receiver trace in {path}")
        data = CubicSpline(time, field)(TIMES)
        n = int(group.attrs["triangles"])
        degrees = group["hp/orders"][:] if "hp" in group else np.full(n, group.attrs["order"])
        counts = (degrees + 1) * (degrees + 2) // 2
        report = dict(
            gmsh=group.attrs["gmsh_version"],
            backend=group.attrs["backend"],
            mesh_sha256=group.attrs["mesh_sha256"],
            triangles=n,
            degree_counts=np.bincount(degrees, minlength=5)[1:].tolist(),
            field_dofs=int(3 * counts.sum()),
            integration_dt_ps=float(1e12 * group.attrs["integration_dt"]),
            sample_dt_ps=float(1e12 * f.attrs["dt"]),
            time_loop_s=float(group.attrs["time_loop_seconds"]),
            total_s=elapsed,
        )
        if "mesh_refinement" in group:
            refinement = group["mesh_refinement"]
            step = refinement["pass_1"]
            report.update(
                refinement_s=float(refinement.attrs["elapsed_seconds"]),
                remeshed=bool(step.attrs["accepted"]),
                decision=step.attrs["reason"],
                marked=len(step["scores"]),
            )
        return report, data


def run(output, case, gpu):
    output.mkdir(parents=True, exist_ok=True)
    traces, report = {}, {}
    for tag in ("absent", "present"):
        path = output / f"{case}_{tag}.h5"
        if path.exists():
            raise FileExistsError(path)
        elapsed = solve(path.with_suffix(""), case, tag == "present", gpu)
        report[tag], traces[tag] = measure(path, elapsed)
        print(case, tag, report[tag], flush=True)
    echo = traces["present"] - traces["absent"]
    np.savetxt(
        output / f"{case}.csv",
        np.column_stack((TIMES, traces["absent"], traces["present"], echo)),
        delimiter=",",
        header="time_s,absent_Ez_V_per_m,present_Ez_V_per_m,echo_Ez_V_per_m",
        fmt="%.13g",
    )
    (output / f"{case}.json").write_text(json.dumps(report, indent=2) + "\n")


def compare(output):
    results, columns = {}, {"time_s": TIMES}
    for name in CASES:
        data = np.loadtxt(output / f"{name}.csv", delimiter=",")
        report = json.loads((output / f"{name}.json").read_text())
        np.testing.assert_allclose(data[:, 0], TIMES, atol=1e-22, rtol=0)
        columns[name + "_V_per_m"] = data[:, 3]
        signal = data[GATE, 3]
        peak = int(np.argmax(np.abs(signal)))
        if name == "reference":
            if not signal.any():
                raise ValueError("The reference has no echo in the selected gate")
            reference, peak_ref = signal, peak
        results[name] = dict(
            relative_l2=float(np.linalg.norm(signal - reference) / np.linalg.norm(reference)),
            peak_time_ns=float(1e9 * TIMES[GATE][peak]),
            peak_shift_ps=float(1e12 * (TIMES[GATE][peak] - TIMES[GATE][peak_ref])),
            peak_V_per_m=float(signal[peak]),
            peak_ratio=float(signal[peak] / reference[peak_ref]),
            pre_echo_rms_V_per_m=float(np.sqrt(np.mean(data[TIMES <= 1.35e-9, 3] ** 2))),
            paired_time_s=sum(run["total_s"] for run in report.values()),
            paired_loop_s=sum(run["time_loop_s"] for run in report.values()),
            runs=report,
        )
    np.savetxt(
        output / "echoes.csv",
        np.column_stack(list(columns.values())),
        fmt="%.10g",
        header=",".join(columns),
        delimiter=",",
    )
    (output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, info in results.items():
        print(name, {k: v for k, v in info.items() if k != "runs"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if not args.compare_only:
        for case in args.cases:
            run(args.output, case, args.gpu)
    if args.compare_only or all((args.output / f"{case}.csv").exists() for case in CASES):
        compare(args.output)
