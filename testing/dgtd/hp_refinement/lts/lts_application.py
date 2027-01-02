"""End-to-end LTS-AB3 propagation through a dielectric interface.

Time the complete standalone solver on a common affine mesh, including
each policy's own pilot. Compare raw Ez traces on both sides of the
interface to uniform P6 at half Courant on that mesh. The reference
checks sensitivity to the time step and is not an exact solution.
"""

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

WINDOW = 1.4e-9
TIMES = np.linspace(0, WINDOW, 1401)
PROFILE = Path(__file__).parent / "results" / "calibration-lts-titan-rtx.json"
POLICIES = ("P6-half", "P5", "P6") + tuple(
    f"{name}-{floor}" for floor in (2, 3) for name in ("current", "calibrated", "guarded", "auto")
)
RECEIVERS = ((0.054, 0.037, 0.041), (0.085, 0.043, 0.038))


def scene_for(policy, profile=PROFILE):
    if policy not in POLICIES:
        raise ValueError(f"Unknown comparison case {policy}")
    scene = g.Scene()
    scene.add(g.TimeWindow(time=WINDOW))
    scene.add(g.OMPThreads(n=1))
    domain = g.DGTDDomain((0, 0, 0), (0.120, 0.080, 0.080))
    scene.add(domain)
    domain.add(g.DGTDMesh("coarser", max_frequency=2.2e9, geometry_order=1))
    hp = None
    if not policy.startswith("P"):
        options = {}
        if not policy.startswith("current"):
            options["cost_profile"] = profile
        if policy.startswith(("guarded", "auto")):
            options["work_reference"] = "arithmetic"
            options["auto_lts_levels"] = policy.startswith("auto")
        hp = _DegreePolicy(
            selector="cost", min_order=int(policy[-1]), refine_fraction=1 / 3, **options
        )
    domain.add(
        OrderSolver(
            field_order=5 if policy == "P5" else 6,
            time_integrator="lts-ab3",
            lts_levels=4,
            courant=0.125 if policy == "P6-half" else 0.25,
            hp_refinement=hp,
        )
    )
    domain.add(g.Material(er=3.0, mr=1, se=0.001, sm=0, id="layer"))
    domain.add(g.Box(p1=(0.065, 0, 0), p2=(0.120, 0.080, 0.080), material_id="layer"))
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=2.2e9, id="pulse"))
    domain.add(g.HertzianDipole((0.028, 0.042, 0.041), "z", "pulse"))
    for pos in RECEIVERS:
        domain.add(g.Rx(p1=pos, outputs=["Ez"]))
    return scene


def run(directory, policy, profile, gpu):
    scene = scene_for(policy, profile)
    path = directory / policy
    if path.with_suffix(".h5").exists():
        raise FileExistsError(path.with_suffix(".h5"))
    start = perf_counter()
    g.run(
        scenes=[scene],
        outputfile=path,
        gpu=[gpu],
        hide_progress_bars=True,
        log_level=40,
    )
    seconds = perf_counter() - start
    with h5py.File(path.with_suffix(".h5")) as h:
        dg = h["dgtd"]
        stats = dg.attrs
        assert stats["time_integrator"] == "lts-ab3" and stats["lts_levels"] == 4
        assert stats["backend"] == "CUDA" and stats["field_precision"] == "double"
        assert stats["curved_tetrahedra"] == 0
        strides = dg["element_time_stride"][:]
        assert np.all(strides[dg["point_sources/src1/elements"][:]] == 1)
        row = dict(
            mesh_sha256=stats["mesh_sha256"],
            gmsh=stats["gmsh_version"],
            tetrahedra=len(strides),
            time_strides={str(k): int(np.sum(strides == k)) for k in (1, 2, 4, 8)},
            fine_step_ps=float(stats["integration_dt"] * 1e12),
            output_samples=int(h.attrs["Iterations"]),
            loop_seconds=float(stats["time_loop_seconds"]),
            total_seconds=seconds,
        )
        if "hp" in dg:
            hp = dg["hp"]
            info = hp.attrs
            assert info["storage"] == "compact" and info["strategy"] == "pilot"
            assert info["predicted_work"] <= info["work_budget"] * (1 + 1e-12)
            row.update(
                degrees=np.bincount(hp["orders"][:], minlength=7)[1:].tolist(),
                active_dofs=int(info["active_dofs"]),
                pilot_seconds=float(dg["mesh_refinement/pass_1"].attrs["pilot_seconds"]),
                refinement_seconds=float(dg["mesh_refinement"].attrs["elapsed_seconds"]),
                budget_fraction=float(info["predicted_work"] / info["work_budget"]),
                tier_bytes=int(info["tier_bytes"]),
                register_bytes=int(info["register_bytes"]),
            )
            if not policy.startswith("current"):
                reference = "legacy" if policy.startswith("calibrated") else "arithmetic"
                assert info["budget_source"] == reference
                assert info["predicted_error"] <= info[f"{reference}_error"]
                row.update(
                    profile=info["cost_profile"],
                    predicted_loop_seconds=float(info["predicted_work"] * WINDOW * 1e-6),
                    changed_strides=int(np.sum(hp["predicted_stride"][:] != strides)),
                )
                if policy.startswith("auto"):
                    assert info["scheduled_work"] == min(hp["level_work"][:])
                    row.update(
                        selected_lts_levels=int(info["selected_lts_levels"]),
                        scheduled_loop_seconds=float(info["scheduled_work"] * WINDOW * 1e-6),
                        level_seconds=(hp["level_work"][:] * WINDOW * 1e-6).tolist(),
                    )
        else:
            row["active_dofs"] = int(dg["final_fields"].size)
    path.with_suffix(".json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    return row


def traces(path):
    with h5py.File(path) as h:
        samples = np.array([h[f"rxs/rx{i}/Ez"][:] for i in (1, 2)])
        time = np.arange(samples.shape[1]) * h.attrs["dt"]
        np.testing.assert_allclose(time[-1], WINDOW, rtol=0, atol=1e-21)
        assert np.isfinite(samples).all() and np.all(np.linalg.norm(samples, axis=1) > 0)
        return CubicSpline(time, samples, axis=1)(TIMES)


def compare(directory):
    rows = {name: json.loads((directory / f"{name}.json").read_text()) for name in POLICIES}
    assert len({row["mesh_sha256"] for row in rows.values()}) == 1
    reference = traces(directory / "P6-half.h5")
    norm = np.linalg.norm(reference, axis=1)
    for name, row in rows.items():
        signal = traces(directory / f"{name}.h5")
        row["peak_abs_V_per_m"] = np.max(np.abs(signal), axis=1).tolist()
        row["relative_l2"] = (np.linalg.norm(signal - reference, axis=1) / norm).tolist()
        row["combined_relative_l2"] = float(
            np.linalg.norm(signal - reference) / np.linalg.norm(reference)
        )
        if name.startswith(("calibrated", "guarded", "auto")):
            with (
                h5py.File(directory / f"{name}.h5") as trial,
                h5py.File(directory / f"current-{name[-1]}.h5") as base,
            ):
                current = base["dgtd/hp/orders"][:]
                row["changed_orders"] = int(np.sum(trial["dgtd/hp/orders"][:] != current))
                if not name.startswith("calibrated"):
                    np.testing.assert_array_equal(trial["dgtd/hp/arithmetic_orders"][:], current)
                if name.startswith("auto"):
                    with h5py.File(directory / f"guarded-{name[-1]}.h5") as fixed:
                        assert fixed.attrs["dt"] == trial.attrs["dt"]
                        np.testing.assert_array_equal(
                            fixed["dgtd/hp/orders"][:], trial["dgtd/hp/orders"][:]
                        )
                        cap = 1 << (row["selected_lts_levels"] - 1)
                        np.testing.assert_array_equal(
                            np.minimum(fixed["dgtd/element_time_stride"][:], cap),
                            trial["dgtd/element_time_stride"][:],
                        )
    return dict(
        window_s=WINDOW,
        samples=len(TIMES),
        receivers_m=RECEIVERS,
        reference="P6-half",
        cases=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="*", choices=POLICIES, default=POLICIES)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for policy in args.cases:
        print(policy, run(args.output, policy, args.profile, args.gpu), flush=True)
    if args.summary is not None:
        summary = compare(args.output)
        args.summary.parent.mkdir(exist_ok=True, parents=True)
        args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
