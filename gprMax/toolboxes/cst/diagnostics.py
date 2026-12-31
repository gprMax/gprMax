"""Report stopping checks and changes between accepted DGTD meshes."""

import json
import math
from pathlib import Path

import h5py
import numpy as np

from .curves import read_scattering


def run_summary(solution):
    """Report the actual final sample and the most recent checkpoint separately."""
    with h5py.File(solution, "r") as f:
        mesh = f["dgtd"]
        result = dict(
            time_s=float((f.attrs["Iterations"] - 1) * f.attrs["dt"]),
            physical_tetrahedra=int(mesh.attrs["physical_tetrahedra"]),
            mesh_sha256=mesh.attrs["mesh_sha256"],
            refinement=[],
            reason="disabled",
        )
        if "feed_refinement" in mesh:
            result["feed_refinement"] = {
                key: value.item() if isinstance(value, np.generic) else value
                for key, value in mesh["feed_refinement"].attrs.items()
            }
        if "mesh_refinement" in mesh:
            refinement = mesh["mesh_refinement"]
            result["base_mesh_sha256"] = refinement.attrs["base_mesh_sha256"]
            for step in refinement.values():
                a = step.attrs
                result["refinement"].append(
                    dict(
                        accepted=bool(a["accepted"]),
                        reason=a["reason"],
                        mesh_sha256=a.get("candidate_mesh_sha256"),
                    )
                )
        if "convergence" in mesh:
            checks = mesh["convergence"]
            a = checks.attrs
            result.update(
                reason=a["reason"],
                energy_tolerance=float(a["energy_tolerance"]),
                dft_tolerance=float(a["dft_tolerance"]),
                consecutive=int(a["consecutive"]),
                eligible_after_s=float(a["eligible_after_s"]),
                time_limit_s=float((a["requested_samples"] - 1) * f.attrs["dt"]),
            )
            if len(checks["time_s"]):
                change = float(checks["relative_dft_change"][-1])
                result["last_check"] = dict(
                    time_s=float(checks["time_s"][-1]),
                    relative_energy=float(checks["relative_energy"][-1]),
                    relative_dft_change=change if math.isfinite(change) else None,
                    consecutive_passes=int(checks["consecutive_passes"][-1]),
                )
        return result


def compare_scattering(before, after):
    """Compare valid complex power waves, without interpolation across missing samples."""

    def channels(path):
        curves, _ = read_scattering([path])
        return {key: {f: complex(x, y) for f, x, y in rows} for key, rows in curves.items()}

    old, new = channels(before), channels(after)
    result = []
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key, {}), new.get(key, {})
        common = a.keys() & b.keys()
        worst = max(sorted(common), key=lambda f: abs(a[f] - b[f]), default=None)
        result.append(
            dict(
                destination=list(key[:2]),
                source=list(key[2:]),
                common_points=len(common),
                before_points=len(a),
                after_points=len(b),
                max_abs_delta_s=None if worst is None else abs(a[worst] - b[worst]),
                frequency_ghz=worst,
            )
        )
    return result


def write_summary(directory, solution="simulation.h5"):
    directory = Path(directory)
    report = run_summary(directory / solution)
    (directory / "convergence.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    reason = {
        "time_window": "time limit reached before convergence",
        "disabled": "convergence check disabled",
        "converged": "converged",
    }[report["reason"]]
    print(f"DGTD {reason} at {report['time_s']*1e9:.5g} ns")
    for i, step in enumerate(report["refinement"], 1):
        print(f"Mesh refinement {i}: {step['reason']}")
    return report
