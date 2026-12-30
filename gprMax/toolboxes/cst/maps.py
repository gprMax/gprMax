"""CST 2025 Result2D maps on regular grids and full-sphere farfield sources."""

import gzip
import struct

import numpy as np

from gprMax.dgtd.reference import Simplex


def _label(hz):
    return f"{hz / 1e9:.13g} GHz"


def _write_map(path, title, labels, limits, data):
    """CST stores x fastest. The compressed payload is little-endian double."""
    x, y = limits
    ny, nx = data.shape
    if (nx, ny) != (len(x), len(y)) or min(nx, ny) < 2:
        raise ValueError("Map data must have shape (ny, nx)")
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite map values in {title}")
    if np.iscomplexobj(data):
        kind, key, dtype = "COMPLEX", "COMPLEX", "<c16"
    else:
        kind, key, dtype = "MAGNITUDE", "REAL", "<f8"
    fields = {
        "TITLE": title,
        "XLABEL": labels[0],
        "YLABEL": labels[1],
        "XMIN": x[0],
        "XMAX": x[-1],
        "YMIN": y[0],
        "YMAX": y[-1],
        "KEEP_ASPECT_RATIO": "YES" if labels[0].endswith("(mm)") else "NO",
        "NXSTEPS": nx,
        "NYSTEPS": ny,
        "DATA_TYPE": kind,
    }
    header = "".join(f"[{k}]\n{v}\n" for k, v in fields.items())
    header += f"[{key}DATA_DVALUE_BIN_COMPRESSED]\n"
    blob = gzip.compress(np.asarray(data, dtype=dtype).tobytes(), compresslevel=3, mtime=0)
    path.write_bytes(header.encode("ascii") + struct.pack("<I", len(blob)) + blob)


class Maps:
    def __init__(self, directory):
        self.directory = directory
        self.entries = []
        self.names = set()

    def add(self, tree, title, labels, limits, data):
        if tree in self.names:
            raise ValueError(f"Duplicate CST map {tree}")
        self.names.add(tree)
        filename = f"gprmax_{len(self.names):06d}.dat"
        _write_map(self.directory / filename, title, labels, limits, data)
        self.entries.extend(
            [
                "type=s:COLOURMAP",
                "problemclass=s::8:1000",
                "visibility=s:visible",
                "creation=s:external",
                "lifetime=s:rebuild",
                "result=s:1",
                "user_delete=s:1",
                rf"treepath=s:2D/3D Results\gprMax\{tree}",
                f"files=s:{filename}",
                "",
            ]
        )

    def vector(self, tree, field, labels, limits, values, unit):
        """Retain each complex component for phase inspection."""
        title = tree.replace("\\", " - ")
        self.add(
            rf"{tree}\{field} magnitude",
            f"{title} - {field} magnitude ({unit})",
            labels,
            limits,
            np.linalg.norm(values, axis=-1),
        )
        for j, axis in enumerate("xyz"):
            self.add(
                rf"{tree}\{field}{axis}",
                f"{title} - {field}{axis} ({unit})",
                labels,
                limits,
                values[..., j],
            )


def _aperture(port, size):
    """Rasterize each actual FEM triangle, preserving holes and discontinuities."""
    axes = [i for i in range(3) if i != port.attrs["normal_axis"]]
    vertices = port["vertices"][:, axes] * 1000
    labels = tuple("xyz"[i] + " (mm)" for i in axes)
    limits = [np.linspace(a.min(), a.max(), size) for a in vertices.T]
    x, y = np.meshgrid(*limits)
    xy1 = np.stack((x, y, np.ones_like(x)), axis=-1)
    ref = Simplex(int(port.attrs["CrossSectionFEMOrder"]), 2)
    if not np.allclose(port["barycentric"][:], ref.nodes):
        raise ValueError("Unexpected sampling basis in the port field file")
    owner = np.full(x.shape, -1, dtype=int)
    weights = np.zeros(x.shape + (ref.count,))
    for j, tri in enumerate(vertices[port["triangles"][:]]):
        inverse = np.linalg.inv(np.column_stack((tri, np.ones(3))))
        bary = xy1 @ inverse
        mask = (owner < 0) & (bary.min(axis=-1) >= -1e-10)
        owner[mask] = j
        weights[mask] = ref.basis(bary[mask])

    def interpolate(values):
        return np.einsum("ijk,ijkl->ijl", weights, values[owner])

    return labels, limits, interpolate


def mode_maps(maps, project, h5, size=65):
    for number, aperture in project.ports.items():
        port = h5[f"ports/{number}"]
        labels, limits, interpolate = _aperture(port, size)
        freq = port["frequencies"][:]
        if not np.any(np.isclose(freq, project.mode_frequency, rtol=1e-13)):
            raise ValueError("The saved CST mode reference is absent from the anchor set")
        modes = port["mode_indices"][:]
        if len(modes) != aperture.modes:
            raise ValueError("Mismatched number of CST port modes")
        for field, unit in (("E", "V/m"), ("H", "A/m")):
            datasets = [port[f"fields/{field}{a}/values"] for a in "xyz"]
            for i, hz in enumerate(freq):
                label = _label(hz)
                if np.isclose(hz, project.mode_frequency, rtol=1e-13):
                    label += " (reference)"
                for j, mode in enumerate(modes):
                    tree = rf"Modes\Port {number} Mode {mode}\{label}"
                    values = np.stack([d[i, j] for d in datasets], axis=-1)
                    maps.vector(tree, field, labels, limits, interpolate(values), unit)


def _sample(frequencies, hz):
    indices = np.flatnonzero(np.isclose(frequencies, hz, rtol=1e-13))
    if len(indices) != 1:
        raise ValueError(f"Expected exactly one field sample at {hz:g} Hz")
    return indices[0]


def near_maps(maps, project, h5):
    """Publish XY magnitude stacks and three complex cuts through the peak."""
    for field in ("E", "H"):
        for hz in project.frequencies(field.lower() + "field"):
            group = h5["volume_dft"]
            axes = [group[a + "_m"][:] * 1000 for a in "xyz"]
            index = _sample(group["frequency_hz"][:], hz)
            values = group[field][index]
            unit = group[field].attrs["units"]
            # Keep the invalid-sample mask in HDF5. Colour maps require finite pixels.
            values[~group["valid"][:]] = 0
            magnitude = np.linalg.norm(values, axis=-1)
            peak = np.unravel_index(magnitude.argmax(), magnitude.shape)
            base = rf"Near fields\{_label(hz)}\{field}"
            for k, z in enumerate(axes[2]):
                label = f"z = {z:.8g} mm"
                maps.add(
                    rf"{base} stack\{k+1:04d} {label}",
                    f"{field} magnitude ({unit}) - {_label(hz)} - {label}",
                    ("x (mm)", "y (mm)"),
                    axes[:2],
                    magnitude[:, :, k].T,
                )
            for k, normal in enumerate("xyz"):
                label = f"{normal} = {axes[k][peak[k]]:.8g} mm"
                labels = [a + " (mm)" for a in "xyz" if a != normal]
                limits = [v for j, v in enumerate(axes) if j != k]
                cut = np.take(values, peak[k], axis=k).swapaxes(0, 1)
                maps.vector(rf"{base} cuts\{label}", field, labels, limits, cut, unit)


def _write_ffs(path, hz, theta, phi, etheta, ephi):
    """CST farfield source v3.0, no estimated efficiency or accepted power."""
    with path.open("w", encoding="ascii") as fp:
        fp.write("// CST Farfield Source File\n3.0\nFarfield\n1\n")
        fp.write("0 0 0\n0 0 1\n1 0 0\n")
        fp.write(f"-1\n-1\n-1\n{hz:.17g}\n{len(phi)} {len(theta)}\n")
        p, t = np.meshgrid(phi, theta, indexing="ij")
        data = np.stack([p, t, etheta.real, etheta.imag, ephi.real, ephi.imag], axis=-1)
        np.savetxt(fp, data.reshape(-1, 6), fmt="%.15g")


def far_maps(maps, project, h5):
    for hz in project.frequencies("farfield"):
        group = h5["ntff/box/frequency/radiation"]
        pattern = group["far_field/pattern"]
        index = _sample(group["frequencies"][:], hz)
        theta, phi = np.unique(pattern["theta"][:]), np.unique(pattern["phi"][:])
        if not (
            np.array_equal(np.tile(theta, len(phi)), pattern["theta"][:])
            and np.array_equal(np.repeat(phi, len(theta)), pattern["phi"][:])
            and np.allclose(theta, np.linspace(0, 180, len(theta)))
            and np.allclose(phi, np.linspace(0, 360, len(phi), endpoint=False))
        ):
            raise ValueError("Expected a regular full-sphere DGTD pattern")
        phi = np.append(phi, 360)

        def read(name):
            grid = pattern["fields"][name][index].reshape(-1, len(theta))
            return np.concatenate((grid, grid[:1]), axis=0)

        power = pattern["radiated_power"][index]
        if not np.isfinite(power) or power <= 0:
            raise ValueError(f"Invalid radiated power at {hz:g} Hz")
        # Divide both spectral field components by the same factor so that
        # the phase-free 1 m pattern corresponds to 1 W of radiated power.
        et, ep = (read(k) / np.sqrt(power) for k in ("Etheta", "Ephi"))
        tree = rf"Farfields\{_label(hz)}"
        for label, data in (
            ("Directivity (dBi)", np.maximum(read("directivity_dbi"), -120)),
            ("Etheta (V per m)", et),
            ("Ephi (V per m)", ep),
        ):
            maps.add(
                rf"{tree}\{label}",
                f"{_label(hz)} - {label}",
                ("theta (deg)", "phi (deg)"),
                (theta, phi),
                data,
            )
        name = f"gprmax_{hz:.13g}_Hz.ffs"
        _write_ffs(maps.directory / name, hz, theta, phi, et, ep)
