"""Run PEC sphere scattering with gprMax FDTD."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.dgtd._shared.runner import case_parser

import numpy as np
import gprMax as g
from examples.dgtd.pec_sphere.sampling import run_sphere


def build_scene(size):
    scene = g.Scene()
    scene.add(g.TimeWindow(time=2.4e-9))
    dx = size * 0.001
    center = 0.045
    source_half = 0.018
    scene.add(g.Domain(p1=(2 * center,) * 3))
    scene.add(g.Discretisation(p1=(dx,) * 3))
    scene.add(g.PMLThickness(thickness=round(0.015 / dx)))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
    scene.add(
        g.DiscretePlaneWaveAxial(
            p1=(center - source_half,) * 3, p2=(center + source_half,) * 3, axis="x", psi=90, waveform_id="pulse"
        )
    )
    scene.add(g.Sphere(p1=(center,) * 3, r=0.016, material_id="pec", averaging="n"))
    # Principal-plane cuts from forward scatter (0 degrees) to backscatter (180).
    degrees = np.arange(0, 181, 3.0)
    angles = np.deg2rad(degrees)
    theta = np.r_[np.full(len(angles), 90.0), np.rad2deg(np.arccos(np.clip(np.sin(angles), -1, 1)))]
    phi = np.r_[degrees, np.where(degrees > 90, 180.0, 0.0)]
    frequencies = np.arange(2, 5.01, 0.5) * 1e9
    scene.add(g.NTFFSurface(p1=(center - 0.021,) * 3, p2=(center + 0.021,) * 3,
                            origin=(center,) * 3, id="box"))
    scene.add(g.KSIRFrequencyTransform("box", "band", frequencies, save_surface_dft=False, plane_wave_index=0))
    scene.add(g.KSIRFarField(theta=theta, phi=phi, transform_id="band", id="cuts",
                                outputs=("Etheta", "Ephi", "rcs")))
    return scene


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument("--size-mm", type=float, default=1, help="Yee cell spacing in mm (default: 1)")
    args = parser.parse_args()
    run_sphere(build_scene, args, "fdtd90")
