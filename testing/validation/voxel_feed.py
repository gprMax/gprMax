"""Prescribed-current check for a tagged extruded gap in 3D FDTD.

Run with gprMax available on PYTHONPATH. This small experiment checks the
voxel-to-edge mapping and the work identity. It drives an impressed pulse,
without the circuit feedback used in the native volume terminals.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.constants import epsilon_0

import gprMax as g
from gprMax.terminal_geometry import gap_weights


def model(shape):
    scene = g.Scene()
    scene.add(g.Domain((0.032,) * 3))
    scene.add(g.Discretisation((0.001,) * 3))
    scene.add(g.TimeWindow(iterations=160))
    scene.add(g.PMLThickness(thickness=5))
    scene.add(g.OMPThreads(2))
    scene.add(shape)
    return scene


def verify(folder, name, shape, polarisation="z"):
    gap = shape.kwargs["tag"]
    geo = folder / (name + "_geometry")
    scene = model(shape)
    scene.add(g.GeometryObjectsWrite(p1=(0,) * 3, p2=(0.032,) * 3, filename=str(geo)))
    g.run(scenes=[scene], geometry_only=True, outputfile=geo, hide_progress_bars=True, log_level=40)
    with h5py.File(geo.with_suffix(".h5")) as f:
        tags, names = f["tag_data"][:], f["tag_names"].asstr()[:]
    coords, w, count = gap_weights(tags, names, gap, polarisation)
    axis = "xyz".index(polarisation)
    indices = coords[:, axis]
    per_layer = np.bincount(indices - indices.min(), weights=w)
    np.testing.assert_allclose(per_layer, np.ones(count), atol=1e-14)
    # The same terminal weights recover voltage. Test with the actual Yee fields.
    scene = model(shape)
    amplitudes = {}
    for index, value in zip(coords, w):
        point = tuple(index * 1e-3)
        if value not in amplitudes:
            key = amplitudes[value] = f"current_{len(amplitudes)}"
            scene.add(g.Waveform(wave_type="ricker", amp=float(value), freq=10e9, id=key))
        scene.add(g.HertzianDipole(point, polarisation, amplitudes[value]))
        scene.add(g.Rx(p1=point, outputs=["E" + polarisation]))
    path = folder / name
    g.run(
        scenes=[scene],
        outputfile=path,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as f:
        dt = f.attrs["dt"]
        fields = np.stack([f[f"rxs/rx{i + 1}/E{polarisation}"][:] for i in range(len(coords))])
        currents = np.stack(
            [f[f"srcs/src{i + 1}/excitation/samples"][:] for i in range(len(coords))]
        )
    # At t = 0, the curl and initial fields vanish. Check the deposited
    # current independently via Ampere's law on each dual face.
    np.testing.assert_allclose(fields[:, 0], 0)
    assert np.all(currents[:, 0] != 0)
    np.testing.assert_allclose(-epsilon_0 * 1e-6 * fields[:, 1] / dt, currents[:, 0], rtol=1e-10)
    pulse = currents[indices == indices.min()].sum(axis=0)
    np.testing.assert_allclose(currents, w[:, None] * pulse, atol=1e-14)
    # Average the integer E samples to the half-step at which I is imposed.
    field = 0.5 * (fields[:, 1:] + fields[:, :-1])
    voltage = -1e-3 * w @ field
    power = -1e-3 * (field * currents[:, :-1]).sum(axis=0)
    assert np.max(abs(power)) > 0
    mismatch = np.max(abs(power - pulse[:-1] * voltage)) / np.max(abs(power))
    assert mismatch < 1e-12
    cells = np.count_nonzero(tags == list(names).index(gap))
    print(
        name,
        "voxels",
        cells,
        "edges",
        len(w),
        "slice weights",
        per_layer,
        "relative work mismatch",
        mismatch,
    )
    return voltage


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        params = {"material_id": "free_space", "tag": "feed_gap"}
        for name in ("box", "cylinder"):
            voltages = []
            for axis, pol in enumerate("xyz"):
                if name == "box":
                    obj = g.Box(p1=(0.014,) * 3, p2=(0.018,) * 3, **params)
                else:
                    offset = np.eye(3)[axis] * 0.002
                    obj = g.Cylinder(
                        p1=tuple(0.016 - offset), p2=tuple(0.016 + offset), r=0.002, **params
                    )
                voltages.append(verify(Path(d), f"{name}_{pol}", obj, pol))
            for rotated in voltages[1:]:
                np.testing.assert_allclose(rotated, voltages[0], rtol=1e-10, atol=1e-10)
