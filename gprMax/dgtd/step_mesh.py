"""Generate labelled meshes from STEP, caching only immutable worker results."""

import hashlib
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _cache_path(step, options, planar):
    if not step["cache_dir"]:
        return None
    digest = hashlib.sha256()
    description = dict(options, planar=planar)
    # Temporary paths vary from run to run. Include the actual refinement
    # targets and mesh inputs, including material wavelength limits.
    if "targets" in description:
        digest.update(Path(description.pop("targets")).read_bytes())
    description.pop("export", None)
    digest.update(json.dumps(description, sort_keys=True, default=lambda v: v.tolist()).encode())
    for path in dict.fromkeys(item["path"] for item in [step, *step.get("instances", [])]):
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    here = Path(__file__).parent
    for source in (
        "step_mesh.py",
        "step_brep.py",
        "step_cad.py",
        "step_geometry.py",
        "gmsh_reader.py",
        "solid_cad.py",
        "planar_cad.py",
        "terrain_cad.py",
        "../toolboxes/STEPtoVoxel/step_parser.py",
        "../toolboxes/STEPtoVoxel/markers.py",
        "../toolboxes/STEPtoVoxel/step_metadata.py",
        "../toolboxes/STEPtoVoxel/_occ.py",
    ):
        digest.update((here / source).read_bytes())
    for package in ("gmsh", "cadquery-ocp-novtk", "cadquery-ocp", "pythonocc-core"):
        try:
            digest.update(metadata.version(package).encode())
        except metadata.PackageNotFoundError:
            continue
    return Path(step["cache_dir"]) / (digest.hexdigest() + ".npz")


def _run(directory, cmd, stage):
    env = os.environ.copy()
    # Resolve the same gprMax checkout even when running an uninstalled local build.
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-P", *cmd], cwd=directory, env=env, text=True, capture_output=True
    )
    if result.returncode:
        detail = result.stderr.strip() or f"worker exited with status {result.returncode}"
        raise ValueError(f"STEP {stage} failed: {detail}")


def write_report(path, assembly, cache_hit, op, dt, yee_grid, *, field_order, mesh_hash):
    """Add solver-dependent quantities after mesh reuse and time-step selection."""
    report = json.loads(str(assembly))
    report.update(
        cache_hit=bool(cache_hit),
        mesh_sha256=mesh_hash,
        field_order=field_order,
        element_dt_limit_s=float(op.dt_limit),
        integration_dt_s=float(dt),
        limiting_cell_index=int(np.argmin(op.dt_limits)),
    )
    if yee_grid is not None:
        report.update(
            host_dt_s=float(yee_grid.dt),
            substeps_per_half_step=int(yee_grid.dgtd_geometry.steps),
        )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def generate(options, output, *, planar):
    """Keep each CAD library in its own process, passing BREP files and a manifest."""
    directory = output.parent
    cad = options["solid_cad"]
    step = cad["step"]
    cache = _cache_path(step, options, planar)
    if cache and cache.is_file():
        with np.load(cache, allow_pickle=False) as archive:
            data = dict(archive)
        data["msh_file"] = data["msh_file"].tobytes()
        data["step_cache_hit"] = True
        return data

    # A translated array reuses the placed BREP files. Each import into Gmsh
    # still receives fresh entities, translated after assembly rotation.
    exports = {}
    prepared_parts = []
    for i, item in enumerate([step, *step.get("instances", [])]):
        placement = {k: v for k, v in item.items() if k != "instances"}
        keys = ("path", "assignments", "rotate_deg", "rotate_about", "rotate_order")
        key = json.dumps({k: placement[k] for k in keys}, sort_keys=True)
        if key not in exports:
            folder = directory / f"placement{i}"
            folder.mkdir()
            (folder / "step.json").write_text(json.dumps(placement))
            _run(folder, ["-m", "gprMax.dgtd.step_brep", str(folder)], "assembly import")
            exports[key] = str(folder)
        prepared_parts.append(dict(placement, directory=exports[key]))
    inputs = directory / "options.json"
    prepared = dict(cad, step=dict(step, directory=str(directory), placements=prepared_parts))
    request = dict(options, solid_cad=prepared)
    if not planar:
        request["export"] = str(output.with_suffix(".msh"))
    inputs.write_text(json.dumps(request, default=lambda v: v.tolist()))
    worker = "planar_cad.py" if planar else "gmsh_reader.py"
    command = [str(Path(__file__).with_name(worker)), str(inputs), str(output)]
    _run(directory, command, "meshing")
    with np.load(output, allow_pickle=False) as archive:
        data = dict(archive)
    data["step_assembly"] = (directory / "assembly.json").read_text()
    msh = output.with_suffix(".msh").read_bytes()
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        # A reader always observes a complete archive, also during concurrent sweeps.
        with TemporaryDirectory(dir=cache.parent) as tmp:
            pending = Path(tmp) / cache.name
            np.savez(pending, **data, msh_file=np.frombuffer(msh, np.uint8))
            pending.replace(cache)
    data.update(msh_file=msh, step_cache_hit=False)
    return data
