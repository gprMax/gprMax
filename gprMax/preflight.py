"""Pre-flight model validation summary and JSON report generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import humanize
import numpy as np

import gprMax.config as config

logger = logging.getLogger(__name__)


def validate_report_json_path(path: str | Path) -> Path:
    """Validate the destination path for --report-json before building."""
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("report_json must be a non-empty file path.")
    target = Path(path)
    if target.exists() and target.is_dir():
        raise ValueError(f"report_json path is a directory, not a file: {target}")
    parent = target.parent
    if not parent.exists():
        raise ValueError(f"report_json parent directory does not exist: {parent}")
    if not parent.is_dir():
        raise ValueError(f"report_json parent path is not a directory: {parent}")
    return target


def _cfl_limit_dt(grid: Any, mode: str) -> float:
    c = float(config.sim_config.em_consts["c"])
    if mode in ("2D TMx", "2D TEx"):
        inv_sq = (1.0 / grid.dy**2) + (1.0 / grid.dz**2)
    elif mode in ("2D TMy", "2D TEy"):
        inv_sq = (1.0 / grid.dx**2) + (1.0 / grid.dz**2)
    elif mode in ("2D TMz", "2D TEz"):
        inv_sq = (1.0 / grid.dx**2) + (1.0 / grid.dy**2)
    else:
        inv_sq = (1.0 / grid.dx**2) + (1.0 / grid.dy**2) + (1.0 / grid.dz**2)
    return float(1.0 / (c * np.sqrt(inv_sq)))


def _estimate_output_bytes(model: Any) -> int:
    itemsize = int(np.dtype(config.sim_config.dtypes["float_or_double"]).itemsize)
    total = 0
    for grid in [model.G] + list(model.subgrids):
        for rx in getattr(grid, "rxs", ()):
            outputs = getattr(rx, "outputs", ())
            n_comp = len(outputs) if outputs else 6
            total += n_comp * int(model.iterations) * itemsize
        for snap in getattr(grid, "snapshots", ()):
            total += int(getattr(snap, "nbytes", 0))
    for go in getattr(model, "geometryobjects", ()):
        total += int(getattr(go, "datawritesize", 0))
    return total


def _collect_warnings(model: Any, cfl_ratio: float, mesh_res: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    solver = config.sim_config.general.get("solver", "cpu")
    if solver != "cpu":
        if model.subgrids:
            warnings.append("Subgridding is CPU-only; accelerator execution is not supported.")
        if getattr(model.G, "pmlformulation", "") != "HORIPML":
            warnings.append(
                f"PML formulation '{getattr(model.G, 'pmlformulation', '')}' may require CPU fallback."
            )
    if cfl_ratio > 1.0:
        warnings.append(f"Time step exceeds the CFL limit (cfl_ratio={cfl_ratio:.4f}).")
    cells_per_wl = mesh_res.get("cells_per_min_wavelength")
    min_sampling = config.get_model_config().numdispersion["mingridsampling"]
    if cells_per_wl is not None and cells_per_wl < min_sampling:
        warnings.append(
            f"Mesh is under-resolved: {cells_per_wl:.3g} cells per wavelength "
            f"(recommended minimum: {min_sampling})."
        )
    return warnings


def collect_preflight_report(model: Any) -> dict[str, Any]:
    """Collect structured pre-flight diagnostics from a built Model."""
    grid = model.G
    model_cfg = config.get_model_config()
    mode = str(model_cfg.mode)
    cfl_limit = _cfl_limit_dt(grid, mode)
    cfl_ratio = float(grid.dt / cfl_limit) if cfl_limit > 0 else 0.0

    disp = getattr(grid, "last_dispersion_analysis", None) or {}
    mat = disp.get("material")
    mesh_resolution = {
        "cells_per_min_wavelength": (
            float(disp["N"]) if disp.get("N") is not None else None
        ),
        "min_wavelength_m": (
            float(disp["wavelength"]) if disp.get("wavelength") is not None else None
        ),
        "limiting_material": getattr(mat, "ID", None),
        "max_frequency_hz": (
            float(disp["maxfreq"])
            if isinstance(disp.get("maxfreq"), (int, float, np.floating))
            else None
        ),
        "phase_velocity_error_pct": (
            float(disp["deltavp"]) if disp.get("deltavp") is not None else None
        ),
    }

    mem_info = getattr(model, "preflight_memory", None) or {}
    build_bytes = int(mem_info.get("build_bytes", 0))
    run_bytes = int(mem_info.get("run_bytes", model_cfg.mem_use))
    peak_bytes = max(build_bytes, run_bytes)
    solver = config.sim_config.general.get("solver", "cpu")
    vram_bytes = run_bytes if solver in {"cuda", "opencl", "metal"} else None

    warnings = _collect_warnings(model, cfl_ratio, mesh_resolution)
    input_path = getattr(config.sim_config, "input_file_path", None)

    return {
        "title": getattr(model, "title", ""),
        "model_number": int(model_cfg.model_num) + 1,
        "input_file": str(input_path) if input_path is not None else None,
        "mode": mode,
        "solver": solver,
        "grid": {
            "nx": int(grid.nx),
            "ny": int(grid.ny),
            "nz": int(grid.nz),
            "cells": int(grid.nx * grid.ny * grid.nz),
            "dx": float(grid.dx),
            "dy": float(grid.dy),
            "dz": float(grid.dz),
            "domain": [
                float(grid.nx * grid.dx),
                float(grid.ny * grid.dy),
                float(grid.nz * grid.dz),
            ],
            "subgrid_count": len(model.subgrids),
        },
        "time": {
            "dt": float(grid.dt),
            "iterations": int(model.iterations),
            "time_window": float(model.timewindow),
            "cfl_limit_dt": cfl_limit,
            "cfl_ratio": cfl_ratio,
        },
        "mesh_resolution": mesh_resolution,
        "memory_bytes": {
            "build_estimated": build_bytes,
            "run_estimated": run_bytes,
            "peak_estimated": peak_bytes,
            "vram_estimated": vram_bytes,
        },
        "output_bytes_estimated": _estimate_output_bytes(model),
        "warnings": warnings,
    }


def format_preflight_summary(report: dict[str, Any]) -> str:
    """Format a human-readable pre-flight summary for terminal output."""
    g = report["grid"]
    t = report["time"]
    m = report["mesh_resolution"]
    mem = report["memory_bytes"]
    wl = (
        f"{m['cells_per_min_wavelength']:.3g} cells/lambda_min ({m['limiting_material']})"
        if m["cells_per_min_wavelength"] is not None
        else "n/a"
    )
    vram = (
        humanize.naturalsize(mem["vram_estimated"])
        if mem["vram_estimated"] is not None
        else "n/a (CPU)"
    )
    lines = [
        f"Pre-flight summary (model {report['model_number']}, {report['mode']}, solver={report['solver']}):",
        f"  Grid: {g['nx']} x {g['ny']} x {g['nz']} ({g['cells']} cells), "
        f"dx={g['dx']:g} m, dy={g['dy']:g} m, dz={g['dz']:g} m",
        f"  Time: dt={t['dt']:.6g} s, iterations={t['iterations']}, "
        f"CFL ratio={t['cfl_ratio']:.4f}",
        f"  Mesh resolution: {wl}",
        f"  Estimated memory: RAM={humanize.naturalsize(mem['peak_estimated'])}, VRAM={vram}",
        f"  Estimated output size: {humanize.naturalsize(report['output_bytes_estimated'])}",
    ]
    if report["warnings"]:
        lines.append("  Warnings:")
        for w in report["warnings"]:
            lines.append(f"    - {w}")
    return "\n".join(lines)


def write_preflight_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write the structured pre-flight report as UTF-8 JSON."""
    target = validate_report_json_path(path)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return target
