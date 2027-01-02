"""Report stopping checks and automatic DGTD mesh refinement."""

import json
import math
from pathlib import Path

import h5py
import numpy as np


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
            if "base_tetrahedra" in refinement.attrs:
                result["base_tetrahedra"] = int(refinement.attrs["base_tetrahedra"])
            for step in refinement.values():
                a = step.attrs
                details = dict(
                    accepted=bool(a["accepted"]),
                    reason=a["reason"],
                    mesh_sha256=a.get("candidate_mesh_sha256"),
                )
                for key in (
                    "pilot_seconds",
                    "pilot_tetrahedra",
                    "candidate_tetrahedra",
                    "candidate_dt",
                    "work_ratio",
                ):
                    if key in a:
                        details[key] = a[key].item()
                if "marked_centers" in step:
                    details["marked"] = len(step["marked_centers"])
                result["refinement"].append(details)
        if "convergence" in mesh:
            checks = mesh["convergence"]
            a = checks.attrs
            result.update(
                reason=a["reason"],
                energy_db=float(a["energy_db"]),
                dft_tolerance=float(a["dft_tolerance"]) if "dft_tolerance" in a else None,
                consecutive=int(a["consecutive"]),
                eligible_after_s=float(a["eligible_after_s"]),
                time_limit_s=float((a["requested_samples"] - 1) * f.attrs["dt"]),
            )
            if len(checks["time_s"]):
                change = float(checks["relative_dft_change"][-1]) if "relative_dft_change" in checks else None
                result["last_check"] = dict(
                    time_s=float(checks["time_s"][-1]),
                    relative_energy=float(checks["relative_energy"][-1]),
                    relative_dft_change=change if change is not None and math.isfinite(change) else None,
                    consecutive_passes=int(checks["consecutive_passes"][-1]),
                )
        return result


def _print_pass(name, step):
    status = "accepted" if step["accepted"] else f"skipped ({step['reason']})"
    parts = [f"{name}: {status}"]
    for key, label in (
        ("pilot_seconds", "pilot {:.3g} s"),
        ("pilot_tetrahedra", "{} pilot tetrahedra"),
        ("marked", "{} marked"),
        ("candidate_tetrahedra", "{} candidate tetrahedra"),
        ("candidate_dt", "dt {:.4g} s"),
        ("work_ratio", "estimated work {:.3g}x"),
    ):
        if key in step:
            parts.append(label.format(step[key]))
    print(", ".join(parts))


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
    if "feed_refinement" in report:
        _print_pass("Feed sizing", report["feed_refinement"])
    if "base_mesh_sha256" in report:
        if "base_tetrahedra" in report:
            print(f"Base mesh: {report['base_tetrahedra']} tetrahedra")
        for i, step in enumerate(report["refinement"], 1):
            _print_pass(f"Mesh refinement {i}", step)
        print(f"Final mesh: {report['physical_tetrahedra']} physical tetrahedra")
    return report
