"""Write native CST port-mode frequency maps from triangular FEM basis fields."""

import json
import struct

import numpy as np
from scipy.constants import c

from gprMax.dgtd.reference import Simplex

from .native import (
    element,
    field_metadata,
    numbers,
    tree_item,
    write_slim,
    write_xml,
)
from .signals import mode_signals


def _mode_index(files, kind=1):
    """CST's frequency map indexes variable-length records by absolute byte offset."""
    offsets = []
    payload = bytearray()
    key = b"@Frequency\0"
    start = 64 + 4 + len(key)
    for i, (hz, filename) in enumerate(files):
        name = filename.encode("ascii") + b"\0"
        offsets.append(start + len(payload))
        payload += struct.pack("<idi", i, hz, len(name)) + name
    header = struct.pack(
        "<d14i",
        2003.04,
        64,
        0,
        kind,
        len(files),
        1,
        start,
        start + len(payload),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    return (
        header
        + struct.pack("<i", len(key))
        + key
        + payload
        + np.asarray(offsets, dtype="<i4").tobytes()
    )


def _triangular_port(directory, project, port, number):
    """Sample the aperture solver's own triangles at CST's six reference nodes."""
    normal = int(port.attrs["normal_axis"])
    vertices = port["vertices"][:]
    triangles = port["triangles"][:]
    xyz = vertices[triangles]
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, normal]
    direction = -1 if port.attrs["direction"] == "-" else 1
    swap = n * direction < 0
    triangles[swap] = triangles[swap][:, [0, 2, 1]]
    coords = vertices[triangles] / project.length_scale
    write_slim(
        directory / f"Port{number}.slim",
        vertices / project.length_scale,
        triangles,
        np.ones(len(triangles), int),
    )
    ref = Simplex(int(port.attrs["CrossSectionFEMOrder"]), 2)
    if not np.allclose(port["barycentric"][:], ref.nodes):
        raise ValueError("Unexpected sampling basis in the port field file")
    mass = np.abs(n)[:, None, None] * ref.mass
    corners = np.eye(3)
    samples = np.vstack((corners, (1 - corners) / 2))
    basis, flipped = ref.basis(samples), ref.basis(samples[:, [0, 2, 1]])

    def interpolate(field):
        # The tetrahedral viewer stores global Cartesian vectors.
        values = field[..., np.argsort([(normal + 1) % 3, (normal + 2) % 3, normal])]
        out = basis @ values
        out[swap] = flipped @ values[swap]
        return out

    return normal, coords, mass, interpolate


def _port_info(project, number, mode, magnetic, meta):
    """Frequency-specific triangular port aperture axes and wave data."""
    port = project.ports[number]
    j = "xyz".index(port.orientation[0])
    u, v = (j + 1) % 3, (j + 2) % 3
    lo, hi = np.asarray((port.lo, port.hi)) / project.length_scale
    hz = meta["calculation frequency"]
    data = bytearray(448)
    struct.pack_into(
        "<d12i",
        data,
        0,
        2006.08,
        len(data),
        0,
        number,
        mode,
        0,
        0,
        0,
        0,
        0,
        magnetic,
        3,
        0,
    )
    struct.pack_into("<d", data, 56, meta["accuracy"])
    struct.pack_into("<12d", data, 64, *lo, *np.eye(3)[u], *np.eye(3)[v], *np.eye(3)[j])
    struct.pack_into("<2d", data, 168, *([hi[u] - lo[u]] * 2))
    struct.pack_into("<2d", data, 208, *([hi[v] - lo[v]] * 2))
    struct.pack_into(
        "<2d",
        data,
        224,
        meta["gamma imag (beta)"] * c / (2 * np.pi * hz),
        -meta["gamma real (alpha)"] * c / (2 * np.pi * hz),
    )
    struct.pack_into("<5d", data, 328, hz, 1.0, meta["wave impedance real"], 0.0, 1.0)
    struct.pack_into("<3i", data, 412, 1, 0, -1)
    return data


def _sct(coords, values, magnetic, hz, project):
    """Complex field samples on the triangular aperture in CST surface order."""
    n = len(coords)
    header = bytearray(450)
    struct.pack_into("<iiB9i", header, 0, 20130722, len(header), 1, n, 2, 6, 3, 0, 6, n, 0, 0)
    for j, a in enumerate("xyz"):
        law = project.symmetry[a]
        if law != "none":
            sign = -1 if (law == "magnetic") == bool(magnetic) else 1
            parity = [sign if j != k else -sign for k in range(3)]
            struct.pack_into("<3i", header, 45 + 12 * j, *parity)
    struct.pack_into(
        "<iiBii11sdi", header, 81, 102, 89 + magnetic, 0, 1, 11, b"@Frequency\0", hz, -1
    )
    struct.pack_into("<d", header, 145, project.length_scale)
    struct.pack_into("<i", header, 446, 1)
    return (
        bytes(header)
        + bytes(4 * n)
        + coords.astype("<f8").tobytes()
        + values.astype("<c16").tobytes()
    )


def _wave_impedance(e, h, mass):
    # Same field impedance as the DG wave projector. A quasi-TEM line
    # impedance needs an independent voltage path and cannot be inferred here.
    dual = mass @ h.conj()
    flux = np.sum(e[..., 0] * dual[..., 1] - e[..., 1] * dual[..., 0])
    return np.vdot(e, mass @ e) / flux.conjugate() if flux != 0 else 0j


def _info(hz, beta, impedance, index, residual):
    return {
        "accuracy": float(residual),
        "calculation frequency": float(hz),
        "calculation frequency unit": "&U:Hz^1",
        "cut off frequency": 0.0,
        "cut off frequency unit": "&U:Hz^1",
        "gamma imag (beta)": float(beta.real),
        "gamma real (alpha)": float(-beta.imag),
        "gamma unit": "&U:1^1.:m^-1",
        "line impedance real": 0.0,
        "line impedance imag": 0.0,
        "line impedance unit": "&U:Ohm^1",
        "mode type": "UNDEF",
        "mode name": "",
        "simulation point id": index,
        "wave impedance real": float(impedance.real),
        "wave impedance imag": float(impedance.imag),
        "wave impedance sigma": 0.0,
        "wave impedance unit": "&U:Ohm^1",
    }


def _write_mode(directory, project, port, number, mode, j, indices, grid):
    normal, mesh, mass, interpolate = grid
    axes = [(normal + 1) % 3, (normal + 2) % 3, normal]
    plane = (np.eye(3)[normal], port.attrs["plane_m"] / project.length_scale)
    freq = port["frequencies"][:]
    beta = port["beta_rad_per_m"][:, j]
    prefix = f"Port{number}"
    fields = [[port[f"fields/{field}{axis}/values"] for axis in "xyz"] for field in "EH"]
    files = [[], []]
    details = [[], []]
    frames = []
    impedances = np.empty(len(freq), complex)
    for frame, i in enumerate(indices):
        hz = freq[i]
        f = hz / project.frequency_scale
        suffix = f"(#{frame:04d})"
        e, h = (np.stack([components[a][i, j] for a in axes], axis=-1) for components in fields)
        impedance = _wave_impedance(e[..., :2], h[..., :2], mass)
        impedances[i] = impedance
        if port.attrs.get("direction", "+") == "-":
            e[..., 2] *= -1
            h[..., :2] *= -1
        residual = (
            port["modal_basis/channel_residual"][i, j]
            if "modal_basis/channel_residual" in port
            else 0
        )
        meta = _info(hz, beta[i], impedance, frame, residual)
        header = {
            "port mode meta data": {
                "mode id": int(mode),
                "mode meta data": [meta],
                "port id": number,
                "port mesh type": "tet",
                "port mode solver type": "discrete",
                "version": 0,
            }
        }
        info = f"{prefix}_Info{mode}{suffix}.mmd"
        (directory / info).write_text(json.dumps(header, indent=4), encoding="ascii")
        frames.append((f, info))
        for m, field in enumerate((e, h)):
            name = f"{prefix}_{'eh'[m]}{mode}"
            detail = f"{prefix}_{'eh'[m]}Info{mode}{suffix}.pmf"
            (directory / detail).write_bytes(_port_info(project, number, mode, m, meta))
            details[m].append((hz, detail))
            filename = name + suffix + ".sct"
            (directory / filename).write_bytes(_sct(mesh, interpolate(field), m, hz, project))
            files[m].append((hz, filename))
    (directory / f"{prefix}_Info{mode}.pmm").write_bytes(
        _mode_index([(freq[i], frame[1]) for i, frame in zip(indices, frames)], 2)
    )
    entries = []
    for field, file_list in zip("EH", files):
        component = field.lower() + str(mode)
        name = f"{prefix}_{component}"
        label = f"{prefix} {component}"
        rex, groups = field_metadata(
            label, field, 0, {"min": "0 0 0", "max": "0 0 0"}, len(frames), plane
        )
        detail = f"{prefix}_{field.lower()}Info{mode}.pmm"
        (directory / detail).write_bytes(_mode_index(details[int(field == "H")], 2))
        aperture = project.ports[number]
        lo, hi = np.asarray([aperture.lo, aperture.hi]) / project.length_scale
        u, v = axes[:2]
        corners = np.tile(lo, (4, 1))
        corners[:2, u] = hi[u]
        corners[1:3, v] = hi[v]
        sign = -1 if aperture.orientation.endswith("max") else 1
        rex.find("WaveguidePort").attrib.update(
            points=numbers(corners.ravel()), normal=numbers(sign * plane[0])
        )
        for i, ((f, info), (_, filename)) in enumerate(zip(frames, file_list)):
            frame = element(groups, "Frame", index=i, characteristic=f)
            element(frame, "PortModeInfoFile", filename=info)
            element(
                frame,
                "FieldResultFile",
                filename=filename,
                type="sct",
                meshname=prefix + ".slim",
            )
        write_xml(directory / (name + "_pmm.rex"), rex)
        (directory / (name + ".pmm")).write_bytes(_mode_index(file_list, 16))
        entries.append(
            tree_item(
                "MODEMAP",
                rf"2D/3D Results\Port Modes\{prefix}\{component}",
                name + ".pmm",
                name + "_pmm.rex",
            )
        )
    return entries, impedances


def mode_entries(directory, project, h5, signals=None):
    """Show every tracked frequency in one mode item, starting nearest the CST reference."""
    entries = []
    for number, aperture in project.ports.items():
        port = h5[f"ports/{number}"]
        grid = _triangular_port(directory, project, port, number)
        freq = port["frequencies"][:]
        reference = int(np.argmin(np.abs(freq - project.mode_frequency)))
        indices = [reference] + [i for i in range(len(freq)) if i != reference]
        modes = port["mode_indices"][:]
        if len(modes) != aperture.modes:
            raise ValueError("Mismatched number of CST port modes")
        for j, mode in enumerate(modes):
            views, z = _write_mode(directory, project, port, number, mode, j, indices, grid)
            entries.extend(views)
            if signals is not None:
                keep = (freq >= project.band[0]) & (freq <= project.band[1])
                beta = port["beta_rad_per_m"][:, j]
                signals.extend(mode_signals(number, mode, freq[keep], beta[keep], z[keep]))
    return entries
