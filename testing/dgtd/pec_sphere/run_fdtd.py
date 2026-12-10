"""Run PEC sphere scattering with gprMax FDTD."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from testing.dgtd.runner import case_parser

import gprMax as g
from testing.dgtd.pec_sphere.sampling import RADIUS, receivers, run_sphere


def build_scene(folder, case, size):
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
    scene.add(g.Sphere(p1=(center,) * 3, r=RADIUS, material_id="pec", averaging="n"))
    receivers(scene, False, center, 0.021)
    return scene


if __name__ == "__main__":
    parser = case_parser(__file__, __doc__)
    parser.add_argument("--size-mm", type=float, default=1, help="Yee cell spacing in mm (default: 1)")
    args = parser.parse_args()
    run_sphere(build_scene, args, "fdtd90")
