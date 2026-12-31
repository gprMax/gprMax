"""Write gprMax results beside a CST project or an optional project copy."""

import shutil
import tempfile
import warnings
from pathlib import Path

import h5py

from .curves import read_rcs, read_scattering, write_curves
from .farfield import display_mesh, farfield_entries
from .modes import mode_entries
from .native import write_metadata
from .project import read_project
from .tetra import write_fields, write_tetrahedra


def _require_unused(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(
            f"{path} already exists. Choose a new project with --output or the Python target argument."
        )


def check_target(project, target, *, run=False):
    """Check the result paths before starting an export or a DGTD run."""
    output = Path(project if target is None else target)
    if output.suffix.lower() != ".cst":
        raise ValueError("Specify a .cst project path")
    folder = output.with_suffix("")
    if target is not None:
        _require_unused(output)
        _require_unused(folder)
    elif folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise FileExistsError(folder)
    _require_unused(folder / "Result")
    if run:
        _require_unused(folder / "DGTD")
    return output


def _excitation(model, solution, curves):
    """Label each field with the drive used in this run, independent of CSV order."""
    drives = [
        (int(name.removeprefix("port")), int(port.attrs["ExcitationMode"]))
        for name, port in solution.get("eigenmode_ports", {}).items()
        if port.attrs.get("IsSource", False)
    ]
    if model.voltage_port:
        return str(model.voltage_port)
    if model.discrete:
        drives = [
            (number, 1)
            for i, number in enumerate(sorted(model.discrete), 1)
            if solution[f"tls/tl{i}/Vinc"][:].any()
        ]
    if not drives:
        drives = sorted({key[2:] for key in curves})
    if not drives and len(model.ports) == 1 and next(iter(model.ports.values())).modes == 1:
        drives = [(next(iter(model.ports)), 1)]
    if len(drives) != 1:
        raise ValueError("Expected a single isolated drive for the CST field results")
    port, mode = drives[0]
    if port in model.discrete and mode == 1:
        return str(port)
    if port not in model.ports or not 1 <= mode <= model.ports[port].modes:
        raise ValueError("Field excitation does not match the CST project")
    return str(port) if model.ports[port].modes == 1 else f"{port},{mode}"


def publish(project, target=None, *, modes=None, solution=None, scattering=(), active=False):
    """Write CST results beside project, or create a separate copy at target."""
    output = check_target(project, target)
    return _publish(project, output, modes=modes, solution=solution, scattering=scattering, active=active)


def _publish(project, target, *, modes=None, solution=None, scattering=(), active=False):
    """Publish to a checked destination whose DGTD directory may now exist."""
    project = Path(project)
    model = read_project(project)
    solutions = (
        []
        if solution is None
        else (list(solution) if isinstance(solution, (tuple, list)) else [solution])
    )
    if model.plane_wave is not None and (scattering or len(solutions) != 1):
        raise ValueError("RCS requires one plane-wave solution and no port sweeps")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        result = Path(tmp) / "Result"
        result.mkdir()
        curves, entries, views = {}, [], []
        if scattering:
            curves, omitted = read_scattering(scattering, active=active)
            if omitted:
                warnings.warn(f"Excluded {omitted} invalid power-wave samples", stacklevel=2)
            entries = write_curves(
                result,
                curves,
                single_mode=all(p.modes == 1 for p in model.ports.values()),
                active=active,
            )
        if model.ports:
            with h5py.File(modes, "r") as f:
                views = mode_entries(result, model, f)
        if not solutions:
            write_metadata(result, model, display_mesh(model, None))
        seen = set()
        for i, path in enumerate(solutions):
            with h5py.File(path, "r") as f:
                if model.voltage_port:
                    if scattering or len(solutions) != 1:
                        raise ValueError("A voltage-port run has no scattering matrix")
                    line = f[f"ports/cst_line_{model.voltage_port}"]
                    rows = [
                        (hz / 1e9, value.real, value.imag)
                        for hz, value, valid in zip(
                            line["frequency"][:], line["Zin"][:], line["valid_Zin"][:]
                        )
                        if valid and model.band[0] <= hz <= model.band[1]
                    ]
                    if rows:
                        curves = {model.voltage_port: rows}
                        entries = write_curves(result, curves, impedance=True)
                    else:
                        warnings.warn(
                            "No valid in-band impedance bins for voltage port", stacklevel=2
                        )
                plane = model.plane_wave is not None
                excitation = (
                    "pw" if plane else ("Array" if active else _excitation(model, f, curves))
                )
                if excitation in seen:
                    raise ValueError(f"Duplicate CST field excitation {excitation}")
                seen.add(excitation)
                near = f["volume_dft/volume1"] if model.frequencies("efield", "hfield") else None
                far = f["ntff/box/frequency/radiation"] if model.frequencies("farfield") else None
                if "dgtd" not in f or (near is not None and "tetrahedra" not in near):
                    raise ValueError("Missing DGTD mesh or element spectra. Rerun the CST scene")
                identity = f["dgtd"].attrs.get("mesh_sha256")
                if i == 0:
                    mesh_id = identity
                    mesh = display_mesh(model, far)
                    write_metadata(result, model, mesh)
                    geometry = write_tetrahedra(result, model, f["dgtd"])
                elif near is not None and (identity is None or identity != mesh_id):
                    raise ValueError("CST volume fields require a common mesh for all excitations")
                if near is not None:
                    views.extend(write_fields(result, model, near, geometry, excitation))
                if far is not None:
                    if plane:
                        curves = read_rcs(far)
                        entries = write_curves(result, curves, area=True)
                    views.extend(farfield_entries(result, model, far, mesh, excitation))
        for view in views:
            entries.extend(view)
        size = len(curves) + len(views)
        index = ["MWS Result File Version 20150206", f"size=i:{size}", "", *entries]
        (result / "Model.res").write_text("\n".join(index) + "\n", encoding="ascii", newline="\r\n")
        folder = target.with_suffix("")
        folder.mkdir(exist_ok=True)
        _require_unused(folder / "Result")
        result.rename(folder / "Result")
        if target != project:
            with project.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return target
