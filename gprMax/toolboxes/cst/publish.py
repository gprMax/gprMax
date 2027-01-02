"""Write gprMax results beside a CST project or an optional project copy."""

import tempfile
import warnings
from pathlib import Path

import h5py

from .curves import read_rcs, read_scattering, write_curves, write_powers, write_signals
from .destination import destination
from .farfield import antenna_powers, display_mesh, farfield_entries
from .modes import mode_entries
from .native import write_metadata
from .project import read_project
from .signals import (
    balance_signals,
    discrete_signals,
    efficiency_signals,
    guide_signals,
    scattering_signals,
    voltage_signals,
)
from .tetra import write_fields, write_tetrahedra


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


def publish(
    project, target=None, *, overwrite=False, modes=None, solution=None, scattering=(), active=False,
    step=None, step_materials=None,
):
    """Export CST results, numbering collisions or replacing only Result with overwrite=True."""
    with destination(project, target, overwrite=overwrite) as (output, folder):
        _publish(
            project, folder, modes=modes, solution=solution, scattering=scattering, active=active,
            step=step, step_materials=step_materials,
        )
    return output


def _publish(
    project, folder, *, modes=None, solution=None, scattering=(), active=False,
    step=None, step_materials=None,
):
    """Build the native result tree in a checked project directory."""
    model = read_project(project, step=step, step_materials=step_materials)
    solutions = (
        []
        if solution is None
        else (list(solution) if isinstance(solution, (tuple, list)) else [solution])
    )
    if model.plane_wave is not None and (scattering or len(solutions) != 1):
        raise ValueError("RCS requires one plane-wave solution and no port sweeps")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        result = Path(tmp) / "Result"
        result.mkdir()
        curves, entries, views = {}, [], []
        signals = []
        if scattering:
            curves, omitted, modal = read_scattering(scattering, active=active)
            if not curves:
                warnings.warn(
                    f"All {omitted} scattering samples were invalid. Exporting available "
                    "fields and modes without S-parameters. Check the incident spectrum "
                    "and the port validity flags in the DGTD output.",
                    stacklevel=2,
                )
            elif omitted:
                warnings.warn(f"Excluded {omitted} invalid scattering samples", stacklevel=2)
            if modal:
                warnings.warn(
                    f"Exported {len(modal)} traces under DGTD Modal Coefficients. "
                    "Their squared magnitudes do not generally give power ratios.",
                    stacklevel=2,
                )
            if curves:
                entries = write_curves(
                    result,
                    curves,
                    modal=modal,
                    single_mode=all(p.modes == 1 for p in model.ports.values()),
                    active=active,
                )
            if not active:
                signals.extend(balance_signals(model, curves, modal))
            if model.discrete:
                signals.extend(discrete_signals(model, curves, active))
        if model.ports:
            with h5py.File(modes, "r") as f:
                views = mode_entries(result, model, f, signals if not solutions else None)
        if not solutions:
            write_metadata(result, model, display_mesh(model, None))
        power_count = 0
        seen = set()
        for i, path in enumerate(solutions):
            with h5py.File(path, "r") as f:
                if i == 0 and model.ports and "eigenmode_ports" in f:
                    signals.extend(guide_signals(f))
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
                        number = model.voltage_port
                        signals.extend(voltage_signals(
                            number, model.discrete[number].voltage, line.attrs["ReferenceImpedance"], rows
                        ))
                        curves = {number: rows}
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
                        signals.extend(scattering_signals(far))
                        curves = read_rcs(far)
                        entries = write_curves(result, curves, area=True)
                    powers = antenna_powers(model, far)
                    if powers is not None:
                        entries.extend(
                            write_powers(result, excitation, far["frequencies"][:], powers)
                        )
                        power_count += len(powers)
                        signals.extend(efficiency_signals(excitation, far["frequencies"][:], powers))
                    views.extend(farfield_entries(result, model, far, mesh, excitation, powers))
        views.extend(write_signals(result, signals))
        for view in views:
            entries.extend(view)
        size = len(curves) + power_count + len(views)
        if not size and scattering:
            raise ValueError(
                "No valid scattering samples or field monitors to export. "
                "Check the incident spectrum and the port validity flags."
            )
        index = ["MWS Result File Version 20150206", f"size=i:{size}", "", *entries]
        (result / "Model.res").write_text("\n".join(index) + "\n", encoding="ascii", newline="\r\n")
        if (folder / "Result").exists() or (folder / "Result").is_symlink():
            raise FileExistsError(folder / "Result")
        result.rename(folder / "Result")
