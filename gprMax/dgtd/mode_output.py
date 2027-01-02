"""Export native triangular eigenmode fields in the global Cartesian frame."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy.constants import c

from gprMax._version import __version__

from .native_ports import _band
from .vector_port import VectorPort


def _write(path, ports):
    with NamedTemporaryFile(dir=path.parent, suffix=".h5", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with h5py.File(tmp, "w") as h:
            h.attrs.update(
                schema="gprmax-eigenmode-fields",
                schema_version=3,
                discretization="triangular_fem",
                coordinate_units="m",
                gprmax_version=__version__,
                basis_orientation="positive normal",
                normalization="DG projection basis",
            )
            for port in ports:
                group = h.create_group(f"ports/{port.number}")
                axis = "xyz".index(port.normal)
                group.attrs.update(
                    normal_axis=axis,
                    transverse_axes=((axis + 1) % 3, (axis + 2) % 3),
                    direction=port.direction,
                    plane_m=port.corners[0, axis],
                    tracking="auto",
                    verification=port.verification,
                    port_id=f"port{port.number}",
                )
                points, triangles, bary = port.field_mesh
                port.write_diagnostics(group)
                group["vertices"], group["triangles"], group["barycentric"] = points, triangles, bary
                if port.field_geometry is not None:
                    from .geometry import geometry_basis

                    group["geometry_nodes"] = port.field_geometry
                    triangle = geometry_basis(port.geometry_order).triangle
                    group["geometry_barycentric"] = triangle.nodes
                    group["sample_coordinates"] = triangle.basis(bary) @ port.field_geometry
                freq, beta, overlap, power, e, mag = map(np.asarray, zip(*port.field_samples))
                group["frequencies"], group["mode_indices"] = freq, port.indices
                group["frequencies"].attrs["Units"] = "Hz"
                group["beta_rad_per_m"], group["neff"] = beta, beta * c / (2 * np.pi * freq[:, None])
                group["tracking_overlap"], group["power_wave_valid"] = overlap, power
                for prefix, family in (("E", e), ("H", mag)):
                    for j, label in enumerate("xyz"):
                        values = group.create_dataset(
                            f"fields/{prefix}{label}/values", data=family[..., j], compression="gzip", shuffle=True
                        )
                        values.attrs.update(
                            AxisOrder="anchor,mode,triangle,node", Units="V/m" if prefix == "E" else "A/m"
                        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _plot(prefix, port):
    from matplotlib import pyplot as plt
    from matplotlib.collections import PolyCollection

    points, cells, bary = port.field_mesh
    axis = "xyz".index(port.normal)
    axes = [(axis + 1) % 3, (axis + 2) % 3]
    triangles = points[cells][:, :, axes]
    if port.field_geometry is not None:
        # Trace all geometric nodes around the rim of each triangle.
        rim = [0, 1, 3, 4, 5, 2] if port.geometry_order == 2 else [0, 1, 3, 6, 7, 8, 9, 5, 2]
        triangles = port.field_geometry[:, rim][:, :, axes]
    centres = triangles.mean(axis=1)
    hz, _, _, _, electric, magnetic = port.field_samples[len(port.field_samples) // 2]
    for i, mode in enumerate(port.indices):
        fig, panels = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
        for panel, name, field in zip(panels, ("E", "H"), (electric, magnetic)):
            uv = field[i].mean(axis=1)[:, axes]
            magnitude = np.linalg.norm(uv, axis=1)
            polygons = PolyCollection(triangles, array=magnitude, linewidth=0)
            panel.add_collection(polygons)
            if np.any(magnitude):
                panel.quiver(*centres.T, *uv.real.T)
            panel.autoscale()
            panel.set(
                aspect="equal",
                title=f"Transverse {name}",
                xlabel=f"{'xyz'[axes[0]]} (m)",
                ylabel=f"{'xyz'[axes[1]]} (m)",
            )
            fig.colorbar(polygons, ax=panel, shrink=0.7)
        fig.suptitle(f"Port {port.number}, mode {mode}, {hz / 1e9:g} GHz")
        fig.savefig(prefix.with_name(f"{prefix.name}_Port{port.number}_Mode{mode}.png"), dpi=150)
        plt.close(fig)


def export_port_fields(objects, op, dt, output_prefix, *, preview=None, prepared=None):
    """Prepare only the requested bases; also works before state allocation."""
    requests = [o for o in objects if type(o).__name__ == "EigenmodeFieldOutput"]
    ports = {o.kwargs["port"]: o for o in objects if type(o).__name__ == "EigenmodePort"}
    plotting = {index for index, port in ports.items() if port.kwargs.get("plot_fields")}
    if preview is not None:
        _preview_drives(objects, dt, Path(output_prefix), *preview)
    if not requests and not plotting:
        return
    if len({r.filename for r in requests}) != len(requests):
        raise ValueError("Duplicate DG eigenmode field output filename")
    selected = set(plotting)
    for request in requests:
        selected.update(request.ports or ports)
    if not selected or not selected.issubset(ports):
        raise ValueError("EigenmodeFieldOutput requires prepared numerical DG ports")
    bands = [o for o in objects if type(o).__name__ == "EigenmodeBand"]
    if len(bands) != 1:
        raise ValueError("Numerical port field output requires one EigenmodeBand")
    solved = {} if prepared is None else prepared
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    from .port_modes import port_context

    if prepared is None:
        from .modal_drives import group_drives, study_band

        band = _band(bands[0], dt)
        steps, waveforms = preview or (0, {})
        excitations = [o for o in objects if type(o).__name__ == "EigenmodeExcitation"] if preview else []
        drives = group_drives(excitations)
        study_band(band, excitations, drives, dt, steps, waveforms)
        with port_context(ports[index] for index in selected):
            for index in sorted(selected):
                solved[index] = VectorPort(
                    ports[index], drives.get(index, ()), band, op, None, None, None,
                    dt, steps, waveforms, fields_only=True
                )
    for request in requests:
        _write(prefix.parent / (request.filename + ".modes.h5"), [solved[i] for i in (request.ports or sorted(ports))])
    for number in sorted(plotting):
        _plot(prefix, solved[number])

def _preview_drives(objects, dt, prefix, steps, waveforms):
    """A geometry-only run can be too short for a drive, so plots are opt-in."""
    from .modal_drives import base_samples, group_drives, plot_drives

    drives = group_drives(o for o in objects if type(o).__name__ == "EigenmodeExcitation")
    if not any(d.plot_waveform for channels in drives.values() for d in channels):
        return
    bands = [o for o in objects if type(o).__name__ == "EigenmodeBand"]
    if len(bands) != 1:
        raise ValueError("Waveform plots require one EigenmodeBand")
    band = _band(bands[0], dt)
    drive_count = sum(len(channels) for channels in drives.values())
    for number, channels in drives.items():
        if any(d.plot_waveform for d in channels):
            samples = base_samples(channels, band, dt, steps, waveforms)
            plot_drives(prefix, number, channels, band, samples, dt, drive_count)
