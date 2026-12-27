"""Common Yee exterior, plane wave and observation angles for the PEC sphere."""

import numpy as np

import gprMax as g
from examples.dgtd.pec_sphere.sampling import ANGLE, FREQ

SPACING = 0.0025
CENTER = (0.060,) * 3
INNER_LO = (0.040,) * 3
INNER_HI = (0.080,) * 3


def default_courant(*, dielectric):
    """Match the full-step Yee PEC reference and retain the dielectric benchmark clock."""
    return 0.5 if dielectric else 1.0


def build_host(spacing=SPACING, azimuth=0, polar_angle=90, polarisation=90, duration=1.6e-9):
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.120,) * 3))
    scene.add(g.Discretisation(p1=(spacing,) * 3))
    scene.add(g.TimeWindow(time=duration))
    scene.add(g.OMPThreads(n=4))
    scene.add(g.PMLThickness(thickness=6))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
    excitation = dict(p1=(0.025,) * 3, p2=(0.095,) * 3, psi=polarisation, waveform_id="pulse")
    if azimuth == 0 and polar_angle == 90:
        wave = g.DiscretePlaneWaveAxial(axis="x", **excitation)
    else:
        wave = g.DiscretePlaneWaveAngles(theta=polar_angle, phi=azimuth, **excitation)
    scene.add(wave)
    scene.add(g.NTFFSurface(p1=(0.020,) * 3, p2=(0.100,) * 3, origin=CENTER, id="box"))
    scene.add(
        g.KSIRFrequencyTransform("box", "band", FREQ, save_surface_dft=False, plane_wave_index=0)
    )
    angles = np.deg2rad(ANGLE)
    from gprMax.dgtd.plane_wave import wave_axes

    direction, electric = wave_axes(wave)
    directions = np.vstack(
        [
            np.cos(angles)[:, None] * direction + np.sin(angles)[:, None] * transverse
            for transverse in (np.cross(electric, direction), electric)
        ]
    )
    theta = np.rad2deg(np.arccos(np.clip(directions[:, 2], -1, 1)))
    phi = np.rad2deg(np.arctan2(directions[:, 1], directions[:, 0])) % 360
    scene.add(
        g.KSIRFarField(
            theta=theta, phi=phi, transform_id="band", id="cuts", outputs=("Etheta", "Ephi", "rcs")
        )
    )
    return scene
