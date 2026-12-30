"""Create a separate CST project with externally supplied gprMax results."""

import shutil
import tempfile
import warnings
from pathlib import Path

import h5py

from .curves import read_scattering, write_curves
from .maps import Maps, far_maps, mode_maps, near_maps
from .project import read_project


def check_target(target):
    target = Path(target)
    if target.suffix.lower() != ".cst":
        raise ValueError("Specify a new .cst project path")
    for path in (target, target.with_suffix("")):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    return target


def publish(project, target, *, modes, solution=None, scattering=()):
    """Write CST 2025 views from the matching DGTD run. Never edit existing projects.

    Pass just the modes file for a preview, or also the standalone HDF5 output
    and one or more isolated-drive S-parameter CSVs for a complete experiment.
    """
    project = Path(project)
    target = check_target(target)
    model = read_project(project)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        result = Path(tmp) / "Result"
        result.mkdir()
        maps = Maps(result)
        with h5py.File(modes, "r") as f:
            mode_maps(maps, model, f)
        if solution is not None:
            with h5py.File(solution, "r") as f:
                near_maps(maps, model, f)
                far_maps(maps, model, f)
        curves, entries = {}, []
        if scattering:
            curves, omitted = read_scattering(scattering)
            if omitted:
                warnings.warn(f"Excluded {omitted} invalid power-wave samples", stacklevel=2)
            entries = write_curves(result, curves)
        size = len(curves) + len(maps.names)
        index = ["MWS Result File Version 20150206", f"size=i:{size}", "", *entries, *maps.entries]
        (result / "Model.res").write_text("\n".join(index) + "\n", encoding="ascii", newline="\r\n")
        folder = target.with_suffix("")
        folder.mkdir()
        result.rename(folder / "Result")
        with project.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return target
