"""Compare a mesh-only reference and automatic hp on the same driven air box."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

import gprMax as g


def scene(hp, mode="TM"):
    model = g.Scene()
    model.add(g.TimeWindow(time=5e-10))
    model.add(g.OMPThreads(n=1))
    model.add(g.DomainMode(mode=mode))
    domain = g.DGTDDomain((0.0, 0.0, 0.0), (0.16, 0.16, np.inf))
    domain.add(
        g.DGTDMesh(
            max_frequency=4e9,
            geometry_order=1,
            elements_per_wavelength=16,
            interface_factor=1,
            growth_rate=1.85,
            feed_refinement=False,
        )
    )
    policy = g.DGTDMeshRefinement(
        pilot_preset="fine", max_work_ratio=6, target_size=0.001, hp_refinement=hp
    )
    domain.add(g.DGTDSolver(time_integrator="lts-ab3", mesh_refinement=policy))
    domain.add(g.PMLThickness(thickness=0))
    domain.add(g.Waveform(wave_type="sine", amp=1, freq=1e9, id="pulse"))
    dipole = g.HertzianDipole if mode == "TM" else g.MagneticDipole
    domain.add(dipole(p1=(0.038, 0.038, np.inf), polarisation="z", waveform_id="pulse"))
    domain.add(g.Rx(p1=(0.05, 0.05, np.inf)))
    model.add(domain)
    return model


def compare(output, mode="TM", *, gpu=None, metal=False):
    output.mkdir(exist_ok=True, parents=True)
    field = "Ez" if mode == "TM" else "Hz"
    result = {
        "mode": mode,
        "field": field,
        "triangles": [],
        "loop_s": [],
        "total_s": [],
    }
    for hp, name in [(False, "reference"), (True, "joint")]:
        start = perf_counter()
        g.run(
            scenes=[scene(hp, mode)],
            outputfile=output / name,
            cpu_precision="double",
            gpu=None if gpu is None else [gpu],
            metal=metal or None,
            hide_progress_bars=True,
            log_level=40,
        )
        elapsed = perf_counter() - start
        with h5py.File(output / (name + ".h5")) as f:
            dg = f["dgtd"]
            result["triangles"].append(int(dg.attrs["triangles"]))
            result["loop_s"].append(float(dg.attrs["time_loop_seconds"]))
            result["total_s"].append(elapsed)
            trace = f[f"rxs/rx1/{field}"][:]
            assert np.isfinite(trace).all() and np.linalg.norm(trace) > 0
            clock = dg.attrs["dt"], dg.attrs["integration_dt"], f.attrs["Iterations"]
            if not hp:
                original = trace, clock, dg.attrs["mesh_sha256"]
                result["backend"] = dg.attrs["backend"]
                continue
            reference, expected, mesh = original
            step = dg["mesh_refinement/pass_1"].attrs
            assert step["hp_reference_mesh_sha256"] == mesh and clock == expected
            assert (
                dg.attrs["backend"] == result["backend"]
                and trace.shape == reference.shape
            )
            result.update(
                dt=float(clock[0]),
                integration_dt=float(clock[1]),
                samples=len(trace),
                reason=step["hp_reason"],
                calibration=step.get("hp_calibration", "no feasible candidate"),
                relative_l2=float(
                    np.linalg.norm(trace - reference) / np.linalg.norm(reference)
                ),
            )
            if "hp" in dg:
                degrees, counts = np.unique(dg["hp/orders"], return_counts=True)
                result["orders"] = {
                    f"P{p}": int(n) for p, n in zip(degrees, counts, strict=True)
                }
                result["work_ratio"] = float(step["hp_work_ratio"])
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("TM", "TE"), default="TM")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--gpu", type=int)
    backend.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
