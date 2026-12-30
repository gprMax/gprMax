"""Create a separate CST project with externally supplied gprMax results."""

import shutil
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

import h5py

from .curves import read_scattering, write_curves
from .farfield import display_mesh, farfield_entries
from .modes import mode_entries
from .native import write_metadata, write_volume
from .project import read_project
from .tetra import write_fields, write_tetrahedra


def check_target(target):
    target = Path(target)
    if target.suffix.lower() != ".cst":
        raise ValueError("Specify a new .cst project path")
    for path in (target, target.with_suffix("")):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    return target


def _excitation(model, solution, curves):
    """Label each field with the drive used in this run, independent of CSV order."""
    drives = [
        (int(name.removeprefix("port")), int(port.attrs["ExcitationMode"]))
        for name, port in solution.get("eigenmode_ports", {}).items()
        if port.attrs.get("IsSource", False)
    ]
    if not drives:
        drives = sorted({key[2:] for key in curves})
    if not drives and len(model.ports) == 1 and next(iter(model.ports.values())).modes == 1:
        drives = [(next(iter(model.ports)), 1)]
    if len(drives) != 1:
        raise ValueError("Expected a single isolated drive for the CST field results")
    port, mode = drives[0]
    if port not in model.ports or not 1 <= mode <= model.ports[port].modes:
        raise ValueError("Field excitation does not match the CST project")
    return str(port) if model.ports[port].modes == 1 else f"{port},{mode}"


def publish(project, target, *, modes, solution=None, scattering=(), viewer=None):
    """Write CST 2025 views from the matching DGTD run. Never edit existing projects.

    Pass just the modes file for a preview, or also the standalone HDF5 output
    and one or more isolated-drive S-parameter CSVs for a complete experiment.
    """
    project = Path(project)
    target = check_target(target)
    model = read_project(project)
    if viewer is not None:
        template = read_project(viewer)
        if (
            template.solver != "HF Frequency Domain"
            or replace(model, solver=template.solver) != template
        ):
            raise ValueError("Expected a matching CST HF frequency domain viewer project")
        project, model = Path(viewer), template
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        result = Path(tmp) / "Result"
        result.mkdir()
        curves, entries = {}, []
        if scattering:
            curves, omitted = read_scattering(scattering)
            if omitted:
                warnings.warn(f"Excluded {omitted} invalid power-wave samples", stacklevel=2)
            entries = write_curves(
                result, curves, single_mode=all(p.modes == 1 for p in model.ports.values())
            )
        with h5py.File(modes, "r") as f:
            views = mode_entries(result, model, f)
        if solution is not None:
            with h5py.File(solution, "r") as f:
                excitation = _excitation(model, f, curves)
                tetra = model.solver == "HF Frequency Domain"
                near = None
                if model.frequencies("efield", "hfield"):
                    path = "volume_dft/volume2" if tetra else "volume_dft/volume1"
                    if path not in f:
                        raise ValueError(f"Missing {path}. Rerun the CST scene for near fields")
                    near = f[path]
                far = f["ntff/box/frequency/radiation"] if model.frequencies("farfield") else None
                if tetra and ("dgtd" not in f or (near is not None and "tetrahedra" not in near)):
                    raise ValueError(
                        "Missing DGTD mesh or element spectra. Rerun with save_tetrahedra=True"
                    )
                # CST reconstructs a uniform farfield grid from its bounds
                # for a tetrahedral viewer. The nodal E/H data are independent.
                mesh = display_mesh(model, None if tetra else near, far)
                bounds = write_metadata(result, model, mesh)
                if tetra:
                    geometry = write_tetrahedra(result, model, f["dgtd"])
                    if near is not None:
                        views.extend(write_fields(result, model, near, geometry, excitation))
                elif near is not None:
                    views.extend(write_volume(result, model, near, bounds, excitation, mesh))
                if far is not None:
                    views.extend(farfield_entries(result, model, far, mesh, excitation))
        else:
            write_metadata(result, model, display_mesh(model, None, None))
        for view in views:
            entries.extend(view)
        size = len(curves) + len(views)
        index = ["MWS Result File Version 20150206", f"size=i:{size}", "", *entries]
        (result / "Model.res").write_text("\n".join(index) + "\n", encoding="ascii", newline="\r\n")
        folder = target.with_suffix("")
        folder.mkdir()
        result.rename(folder / "Result")
        with project.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return target
