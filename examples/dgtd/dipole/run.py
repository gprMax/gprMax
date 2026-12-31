"""Radiating 50 mm PEC dipole, a 4 mm gap and a uniform 0.5 mm radius current.

A PEC image plane halves the z extent. The circuit in this half model has
half the voltage and resistance, and carries the full dipole current.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

import gprMax as g


def build(path, level, feed):
    """Write the positive half of the dipole in millimetres and map its air groups."""
    volume = feed == "volume"
    far, local, arm = [(6, 0.94, 1.75), (4.75, 0.70, 1.30), (3.75, 0.52, 0.95)][level]
    materials = {"air": "free_space"}
    support = 1.8
    geometry = """SetFactory("OpenCASCADE");
Box(1)={-44,-44,0,88,88,67};
Box(2)={-2,-2,2,4,4,23};
v()=BooleanDifference{ Volume{1};Delete; }{ Volume{2};Delete; };
"""
    if volume:
        local = [0.43, 0.33, 0.25][level]
        support = 0.5
        materials["feed"] = "free_space"
        geometry += """Cylinder(3)={0,0,0,0,0,2,0.5};
w()=BooleanDifference{ Volume{v()};Delete; }{ Volume{3}; };
Physical Volume("feed")={3};
Physical Volume("air")={w()};
walls()=CombinedBoundary{Volume{w(),3};};
"""
    else:
        geometry += """Physical Volume("air")={v()};
walls()=CombinedBoundary{Volume{v()};};
"""
    path.write_text(
        geometry
        + f"""Physical Surface("pec")={{walls()}};
Mesh.MeshSizeExtendFromBoundary=0;
Mesh.MeshSizeMin={local};
Mesh.MeshSizeMax={far};
Field[1]=MathEval;
Field[1].F="Min({local}+0.45*Max(0,Sqrt(x*x+y*y)-{support})+0.45*Max(0,z-2),{arm}+0.47*Max(0,Max(Max(Abs(x)-2,Abs(y)-2),z-25)))";
Background Field=1;
"""
    )
    scene = g.Scene()
    scene.add(g.OMPThreads(3))
    scene.add(g.TimeWindow(time=3.5e-9))
    domain = g.DGTDDomain()
    domain.add(g.GmshGeometry(path, length_scale=1e-3, materials=materials))
    domain.add(g.DGTDMesh(preset=None, geometry_order=2 if volume else 1))
    domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3", courant=0.25))
    domain.add(g.SymmetryBoundary(face="z0", type="pec"))
    domain.add(g.PMLThickness(thickness_m=(0.012, 0.012, 0.0, 0.012, 0.012, 0.012)))
    domain.add(g.Waveform(wave_type="ricker", amp=0.25, freq=2.5e9, id="pulse"))
    if volume:
        placement = dict(gap="feed", polarisation="z")
    else:
        placement = dict(p1=(0.0, 0.0, 0.0), p2=(0.0, 0.0, 0.002), radius=0.0005)
    domain.add(g.TransmissionLine(**placement, resistance=25.0, waveform_id="pulse"))
    scene.add(domain)
    return scene


def run(out, level, feed, gpu):
    with TemporaryDirectory() as tmp:
        scene = build(Path(tmp) / "dipole.geo", level, feed)
        g.run(
            scenes=[scene],
            outputfile=out,
            hide_progress_bars=True,
            gpu=[gpu] if gpu is not None else None,
        )
    extract(out, feed)


def extract(out, feed):
    """Read a half-domain port record and save the full dipole response."""
    with h5py.File(out.with_suffix(".h5")) as f:
        p = f["tls/tl1"]
        if feed == "line":
            assert p.attrs["FeedCompensation"] == "foster"
        else:
            assert p.attrs["GapVolumeGroup"] == "feed"
        t = p["time"][:]
        v = 2 * p["Vtotal"][:]
        i = p["Itotal"][:]
        vs = 4 * p["Vgenerator"][:]
        np.testing.assert_allclose(vs, v + 50 * i, atol=1e-12)
        mesh_limit = p.attrs["MeshFrequencyLimit"]
        print("Tetrahedra", f["dgtd"].attrs["tetrahedra"])
    freq = np.linspace(1e9, 5e9, 161)
    # Level zero is for a first run. Retain only frequencies resolved by this mesh.
    freq = freq[freq <= mesh_limit]
    if freq.size == 0 or freq[-1] < 3e9:
        raise ValueError("Refine the mesh to cover the 2–3 GHz comparison band.")
    write_spectrum(out, t, v, i, freq)


def write_spectrum(out, t, v, i, freq):
    """Save full-dipole impedance and reflection at a 50 ohm reference."""
    z = impedance(t, v, i, freq)
    s = (z - 50) / (z + 50)
    print("Input impedance at 2.5 GHz", z[np.searchsorted(freq, 2.5e9)])
    np.savetxt(
        out.with_suffix(".csv"),
        np.c_[freq, z.real, z.imag, s.real, s.imag],
        delimiter=",",
        header="frequency_hz,R_ohm,X_ohm,S_real,S_imag",
        comments="",
    )


def impedance(t, v, i, frequencies):
    """Transform V and I on their common clock in small frequency blocks."""
    z = []
    for start in range(0, len(frequencies), 8):
        f = frequencies[start : start + 8]
        phase = np.exp(-2j * np.pi * f[:, None] * t)
        z.append((phase @ v) / (phase @ i))
    return np.concatenate(z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--level", type=int, choices=range(3), default=0)
    parser.add_argument("--feed", choices=("line", "volume"), required=True)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    run(args.output, args.level, args.feed, args.gpu)
