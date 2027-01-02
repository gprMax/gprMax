"""Check a 4 mm square DGTD sheet in a 24 × 24 × 4 mm vacuum PEC cavity.

Run from a source checkout with python -m testing.validation.sheet_feed.
The source is uniform between the PEC end plates, giving a z-invariant
solution and a transverse Dirichlet Green function. A positive real part
of s suppresses the undamped tail of the cavity response.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.constants import c, mu_0

import gprMax as g

SIDE, WIDTH, LENGTH = 24e-3, 4e-3, 4e-3


def reference(s):
    """Input impedance and Hx/I at y = SIDE/4 from the separated sine modes."""
    m = np.arange(1, 400_000, 2)
    gamma = np.sqrt((np.pi * m) ** 2 + (s * SIDE / c) ** 2)
    # The voltage average supplies a second copy of the current profile.
    profile = np.sinc(m * WIDTH / (2 * SIDE))
    z = s * mu_0 * LENGTH * np.sum(profile**2 * np.tanh(gamma / 2) / gamma)
    hx = -(np.exp(-gamma / 4) + np.exp(-3 * gamma / 4)) / (1 + np.exp(-gamma))
    return z, np.sum(hx * profile) / SIDE


def build(directory, h_mm):
    """Fit the sheet and the two edges of its support on every mesh."""
    path = directory / "box.geo"
    # Retain the subdivisions across the entire cavity for reproducible meshes.
    lines = ['SetFactory("OpenCASCADE");']
    for x, dx in [(-12, 10), (-2, 4), (2, 10)]:
        for y in (-12, 0):
            lines.append(f"Box({len(lines)})={{{x},{y},0,{dx},12,4}};")
    lines += [
        "Coherence;",
        "vol()=Volume{:};",
        "walls()=CombinedBoundary{ Volume{vol()}; };",
        'Physical Surface("pec")={walls()};',
        'Physical Volume("air")={vol()};',
        f"Mesh.MeshSizeMax={h_mm}; Mesh.MeshSizeMin={h_mm};",
    ]
    path.write_text("\n".join(lines))
    scene = g.Scene()
    scene.add(g.OMPThreads(3))
    scene.add(g.TimeWindow(time=8e-10))
    domain = g.DGTDDomain()
    domain.add(g.GmshGeometry(path, length_scale=1e-3, materials={"air": "free_space"}))
    domain.add(g.DGTDMesh(preset=None, geometry_order=1))
    domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3"))
    domain.add(g.Plate(p1=(-WIDTH / 2, 0, 0), p2=(WIDTH / 2, 0, LENGTH), tag="sheet"))
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=14e9, id="drive"))
    domain.add(
        g.TransmissionLine(
            gap="sheet", polarisation="z", resistance=50, waveform_id="drive"
        )
    )
    domain.add(g.Rx(p1=(0, SIDE / 4, LENGTH / 2), outputs=["Hx"]))
    scene.add(domain)
    return scene


def compare(path, h_mm):
    with h5py.File(path) as f:
        p = f["tls/tl1"]
        v, i, t = (p[key][:] for key in ("Vtotal", "Itotal", "time"))
        np.testing.assert_allclose(v + 50 * i, 2 * p["Vinc"][:], atol=1e-12)
        hx = f["rxs/rx1/Hx"][:]
        for freq in (2.5e9, 7e9, 11e9):
            s = 27e9 + 2j * np.pi * freq
            phase = np.exp(-s * t)
            z, field = (v @ phase) / (i @ phase), (hx @ phase) / (i @ phase)
            target, magnetic = reference(s)
            yield dict(
                h_mm=h_mm,
                tetrahedra=f["dgtd"].attrs["tetrahedra"],
                frequency_hz=freq,
                decay_per_s=s.real,
                R_ohm=z.real,
                X_ohm=z.imag,
                ref_R_ohm=target.real,
                ref_X_ohm=target.imag,
                Z_relative_error=abs(z / target - 1),
                Hx_relative_error=abs(field / magnetic - 1),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h-mm", type=float, nargs="+", default=[4, 2, 1])
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--csv", type=Path, default=Path("sheet.csv"))
    args = parser.parse_args()
    with args.csv.open("w", newline="") as stream:
        writer = None
        for h in args.h_mm:
            with TemporaryDirectory() as tmp:
                run = Path(tmp) / "run"
                g.run(
                    scenes=[build(Path(tmp), h)],
                    outputfile=run,
                    hide_progress_bars=True,
                    gpu=None if args.gpu is None else [args.gpu],
                )
                rows = list(compare(run.with_suffix(".h5"), h))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            print(
                f"{h:g} mm, maximum relative impedance error {max(r['Z_relative_error'] for r in rows):.4%}"
            )


if __name__ == "__main__":
    main()
