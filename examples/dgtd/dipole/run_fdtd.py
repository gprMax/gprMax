"""Run the 50 mm dipole with a voxelized cylindrical feed on a Yee grid."""

import argparse
from pathlib import Path

import h5py
import numpy as np

import gprMax as g
from examples.dgtd.dipole.run import write_spectrum


def run(path, n, gpu):
    """Native Yee volume terminal on a mesh with n cells per millimetre."""

    def point(x, y, z):
        return ((24 + x) * 1e-3, (24 + y) * 1e-3, z * 1e-3)

    scene = g.Scene()
    scene.add(g.Domain(p1=(0.048, 0.048, 0.047)))
    scene.add(g.Discretisation(p1=((1 / n) * 1e-3,) * 3))
    scene.add(g.PMLThickness(thickness=6 * n))
    scene.add(g.SymmetryBoundary(face="z0", type="pec"))
    scene.add(g.TimeWindow(time=4e-9))
    scene.add(g.OMPThreads(4))
    scene.add(g.Box(p1=point(-2, -2, 2), p2=point(2, 2, 25), material_id="pec"))
    scene.add(
        g.Cylinder(
            p1=point(0, 0, 0), p2=point(0, 0, 2), r=0.0005, tag="feed", material_id="free_space"
        )
    )
    scene.add(g.Waveform(wave_type="ricker", amp=0.25, freq=2.5e9, id="pulse"))
    scene.add(g.TransmissionLine(gap="feed", polarisation="z", resistance=25, waveform_id="pulse"))
    g.run(
        scenes=[scene],
        outputfile=path,
        hide_progress_bars=True,
        gpu=[gpu] if gpu is not None else None,
        gpu_precision="double",
        cpu_precision="double",
    )


def record(path):
    """Align Yee voltage and current samples and recover full-dipole voltage."""
    with h5py.File(path) as h5:
        p = h5["tls/tl1"]
        t = p["time_current"][:]
        raw = p["Vtotal"][: len(t)]
        # Average adjacent electric samples and double the half-model voltage.
        v = np.r_[0.0, raw[1:] + raw[:-1]]
        i = p["Itotal"][: len(t)]
        vs = 100 * p["Iinc"][: len(t)]
        np.testing.assert_allclose(v + 50 * i, vs, atol=1e-12)
        cells = int(np.prod(h5.attrs["nx_ny_nz"]))
    return cells, t, v, i


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cells-per-mm", type=int, choices=(2, 4, 5, 6), default=6)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    run(args.output, args.cells_per_mm, args.gpu)
    cells, t, v, i = record(args.output.with_suffix(".h5"))
    print("Yee cells", cells)
    # Use the same 3.5 ns analysis window as DGTD.
    keep = t <= 3.5e-9 + 1e-19
    write_spectrum(args.output, t[keep], v[keep], i[keep], np.linspace(2e9, 3e9, 41))
