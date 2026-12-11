"""Common Yee exterior, plane wave and observation angles for the PEC sphere."""

import numpy as np

import gprMax as g
from testing.dgtd.pec_sphere.sampling import ANGLE, FREQ

SPACING = 0.0025
CENTER = (0.060,) * 3
INNER_LO = (0.040,) * 3
INNER_HI = (0.080,) * 3


def build_host():
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.120,) * 3))
    scene.add(g.Discretisation(p1=(SPACING,) * 3))
    scene.add(g.TimeWindow(time=1.6e-9))
    scene.add(g.OMPThreads(n=4))
    scene.add(g.PMLThickness(thickness=6))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
    scene.add(
        g.DiscretePlaneWaveAxial(
            p1=(0.025,) * 3, p2=(0.095,) * 3, axis="x", psi=90, waveform_id="pulse"
        )
    )
    scene.add(g.NTFFSurface(p1=(0.020,) * 3, p2=(0.100,) * 3, origin=CENTER, id="box"))
    scene.add(
        g.KSIRFrequencyTransform("box", "band", FREQ, save_surface_dft=False, plane_wave_index=0)
    )
    angles = np.deg2rad(ANGLE)
    theta = np.r_[np.full(len(angles), 90.0), np.rad2deg(np.arccos(np.clip(np.sin(angles), -1, 1)))]
    phi = np.r_[np.rad2deg(angles), np.where(angles > np.pi / 2, 180.0, 0.0)]
    scene.add(
        g.KSIRFarField(
            theta=theta, phi=phi, transform_id="band", id="cuts", outputs=("Etheta", "Ephi", "rcs")
        )
    )
    return scene
