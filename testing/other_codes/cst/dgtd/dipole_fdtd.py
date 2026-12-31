"""Rerun the CST dipole on a uniform Yee mesh in free space.

The 30 mm clearance rounds the CST adapter's quarter wavelength at
2.5 GHz to a whole number of cells. Coordinates below are in millimetres.
The line uses the ordinary FDTD port. The volume and sheet controls are
independent impressed-current experiments for comparing feed geometry.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.constants import c

import gprMax as g
from gprMax.terminal_geometry import gap_weights

CENTER = np.array([44, 44, 67])
# Match the area of the 3 GHz comparison cylinder, in millimetres.
WIDTH_MM = np.sqrt(np.pi) * (c / (100 * 3e9)) * 1e3


def point(x, y, z):
    """Convert a point relative to the dipole centre in mm to model coordinates in m."""
    return tuple((CENTER + (x, y, z)) * 1e-3)


def _weighted_edges(step_mm, sheet=False):
    """Assign uniform volume current by exact overlap of transverse Yee dual cells."""
    w = WIDTH_MM
    n = round(1 / step_mm)
    nodes = np.arange(-n, n + 1) * step_mm
    widths = np.clip(w / 2 + step_mm / 2 - abs(nodes), 0, step_mm)
    np.testing.assert_allclose(widths.sum(), w)
    for x, dx in zip(nodes, widths):
        for y, dy in [(0.0, w)] if sheet else zip(nodes, widths):
            if dx * dy > 0:
                for i in range(4 * n):
                    yield (x, y, -2 + i * step_mm), dx * dy / w**2


def model(step_mm, duration_ns, shape=None):
    if not 0 < step_mm <= 1 or not np.isclose(1 / step_mm, round(1 / step_mm), rtol=1e-12):
        raise ValueError("Choose a grid spacing that divides 1 mm exactly")
    scene = g.Scene()
    scene.add(g.Domain(p1=tuple(2 * CENTER * 1e-3)))
    scene.add(g.Discretisation(p1=(step_mm * 1e-3,) * 3))
    scene.add(g.PMLThickness(thickness=round(12 / step_mm)))
    scene.add(g.TimeWindow(time=duration_ns * 1e-9))
    scene.add(g.OMPThreads(4))
    for z0, z1 in ((-25, -2), (2, 25)):
        scene.add(g.Box(p1=point(-2, -2, z0), p2=point(2, 2, z1), material_id="pec"))
    if shape:
        args = {"tag": "feed_gap", "material_id": "free_space"}
        half = WIDTH_MM / 2
        if shape == "box":
            scene.add(g.Box(p1=point(-half, -half, -2), p2=point(half, half, 2), **args))
        elif shape == "cylinder":
            scene.add(
                g.Cylinder(
                    p1=point(0, 0, -2), p2=point(0, 0, 2), r=half * 2e-3 / np.sqrt(np.pi), **args
                )
            )
        else:
            raise ValueError("Choose box or cylinder")
    return scene


def voxel_edges(step_mm, shape):
    """Measure the actual voxelised gap on a 6 mm crop around the dipole centre."""
    scene = model(step_mm, 6, shape)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "gap"
        scene.add(
            g.GeometryObjectsWrite(p1=point(-3, -3, -3), p2=point(3, 3, 3), filename=str(path))
        )
        g.run(scenes=[scene], geometry_only=True, outputfile=path, hide_progress_bars=True)
        with h5py.File(path.with_suffix(".h5")) as f:
            tags, names = f["tag_data"][:], f["tag_names"].asstr()[:]
    coords, weights, count = gap_weights(tags, names, "feed_gap", "z")
    area = np.count_nonzero(tags == list(names).index("feed_gap")) * step_mm**2 / count
    np.testing.assert_allclose(count * step_mm, 4)
    print("Tagged cross section (mm^2)", area, "weighted Yee edges", len(weights))
    return list(zip(coords * step_mm - 3, weights))


def build_scene(
    step_mm, duration_ns=4, *, volume=False, sheet=False, shape=None, edges=None, gap=None
):
    if sum([volume, sheet, bool(shape), bool(gap)]) > 1:
        raise ValueError("Choose a single current distribution")
    scene = model(step_mm, duration_ns, shape or gap)
    if volume or sheet or shape:
        if edges is None:
            edges = voxel_edges(step_mm, shape) if shape else _weighted_edges(step_mm, sheet)
        drives = {}
        for location, weight in edges:
            if weight not in drives:
                drives[weight] = f"pulse{len(drives)}"
                scene.add(g.Waveform(wave_type="ricker", amp=weight, freq=2.5e9, id=drives[weight]))
            scene.add(
                g.HertzianDipole(p1=point(*location), polarisation="z", waveform_id=drives[weight])
            )
            scene.add(g.Rx(p1=point(*location), outputs=["Ez"]))
        return scene
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=2.5e9, id="pulse"))
    where = (
        {"gap": "feed_gap", "polarisation": "z"}
        if gap
        else {"p1": point(0, 0, -2), "p2": point(0, 0, 2)}
    )
    scene.add(g.TransmissionLine(**where, resistance=50, waveform_id="pulse"))
    return scene


def s11(path, end_ns=None):
    """Compute reflected / incident voltage at the five saved FEM frequencies."""
    with h5py.File(path) as f:
        port = f["tls/tl1"]
        np.testing.assert_allclose(port.attrs["GapLength"], 0.004)
        np.testing.assert_allclose(port.attrs["Resistance"], 50.0)
        times = port["time_voltage"][:]
        if end_ns is not None:
            times = times[times < end_ns * 1e-9]
        incident = port["Vinc"][: len(times)]
        total = port["Vtotal"][: len(times)]
        if "GapVolumeGroup" in port.attrs:
            times = port["time_current"][: len(times)]
            incident = port["Iinc"][: len(times)] * port.attrs["Resistance"]
            total = np.r_[0.0, 0.5 * (total[:-1] + total[1:])]
            np.testing.assert_allclose(
                2 * incident - total,
                port.attrs["Resistance"] * port["Itotal"][: len(times)],
                atol=1e-13,
                rtol=1e-11,
            )
    frequencies = np.linspace(2e9, 3e9, 5)
    dft = np.exp(-2j * np.pi * frequencies[:, None] * times)
    inc = dft @ incident
    if not np.all(abs(inc) > 1e-6 * np.max(abs(np.fft.rfft(incident)))):
        raise ValueError("Insufficient incident wave at a comparison frequency")
    reflected = dft @ (total - incident)
    wave = reflected / inc
    if not np.isfinite(wave).all():
        raise ValueError("Non-finite reflection")
    return frequencies, wave


def distributed_s11(path, step_mm, end_ns=None, *, sheet=False, edges=None):
    """Use the same spatial weights for voltage and current, then refer Zin to 50 ohms."""
    with h5py.File(path) as f:
        dt = f.attrs["dt"]
        voltage = 0
        src = f["srcs/src1/excitation"]
        current = src["samples"][:] / src.attrs["WaveformAmplitude"]
        time_i = np.arange(len(current)) * dt + src.attrs["TimeSampleOffset"]
        weights = list(_weighted_edges(step_mm, sheet)) if edges is None else edges
        if len(weights) != f.attrs["nrx"] or len(weights) != f.attrs["nsrc"]:
            raise ValueError("Current distribution does not match the saved experiment")
        for i, (xyz, weight) in enumerate(weights, start=1):
            rx = f[f"rxs/rx{i}"]
            field = rx["Ez"][:]
            np.testing.assert_allclose(rx.attrs["Position"], point(*xyz))
            np.testing.assert_allclose(
                f[f"srcs/src{i}/excitation/samples"][:], weight * current, atol=1e-15
            )
            voltage -= step_mm * 1e-3 * weight * field
        time_v = np.arange(len(voltage)) * dt + f["rxs/rx1/Ez"].attrs["TimeSampleOffset"]
    frequencies = np.linspace(2e9, 3e9, 5)

    def dft(times, values):
        stop = len(times) if end_ns is None else np.searchsorted(times, end_ns * 1e-9)
        return np.exp(-2j * np.pi * frequencies[:, None] * times[:stop]) @ values[:stop]

    z = dft(time_v, voltage) / dft(time_i, current)
    if not np.isfinite(z).all() or (z.real <= 0).any():
        raise ValueError("Invalid input impedance")
    return frequencies, (z - 50) / (z + 50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step-mm", type=float, default=1)
    parser.add_argument("--gpu", type=int)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--volume", action="store_true", help="Drive a uniform square current column"
    )
    source.add_argument(
        "--sheet", action="store_true", help="Drive a uniform zero-thickness current sheet"
    )
    source.add_argument(
        "--voxel", choices=("box", "cylinder"), help="Prescribe the current in a tagged gap"
    )
    source.add_argument(
        "--gap", choices=("box", "cylinder"), help="Connect a 50 ohm line to a tagged gap"
    )
    args = parser.parse_args()
    distributed = args.volume or args.sheet or bool(args.voxel)
    edges = voxel_edges(args.step_mm, args.voxel) if args.voxel else None
    scene = build_scene(
        args.step_mm,
        duration_ns=6 if distributed else 4,
        volume=args.volume,
        sheet=args.sheet,
        shape=args.voxel,
        gap=args.gap,
        edges=edges,
    )
    options = (
        {"cpu_precision": "double"}
        if args.gpu is None
        else {"gpu": [args.gpu], "gpu_precision": "double"}
    )
    g.run(scenes=[scene], outputfile=args.output, hide_progress_bars=True, **options)
    path = args.output.with_suffix(".h5")
    if distributed:
        f, wave = distributed_s11(path, args.step_mm, sheet=args.sheet, edges=edges)
        _, early = distributed_s11(path, args.step_mm, 4, sheet=args.sheet, edges=edges)
        print("Maximum change from 4 to 6 ns", abs(wave - early).max())
    else:
        f, wave = s11(path)
    print(wave)
    np.savetxt(
        args.output.with_suffix(".csv"),
        np.c_[f, wave.real, wave.imag],
        delimiter=",",
        header="frequency_hz,S_real,S_imag",
        comments="",
    )


if __name__ == "__main__":
    main()
