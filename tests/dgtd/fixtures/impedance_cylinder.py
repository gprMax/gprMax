"""Scattering from a circular cylinder with a scalar impedance wall."""

from math import inf

import numpy as np
from scipy.constants import c, epsilon_0, mu_0
from scipy.special import h2vp, hankel2, jv, jvp

import gprMax as g

FREQUENCY = 1.1e9
RADIUS = 0.024
ANGLES = [0, 45, 90, 135, 180]


def scene(mode="TM", *, coupled=False, copper=False):
    """Illuminate the wall from the left and measure the scattered field."""
    model = g.Scene()
    model.add(g.OMPThreads(n=2))
    model.add(g.DomainMode(mode=mode))
    model.add(g.TimeWindow(time=4e-9))
    if coupled:
        model.add(g.Domain(p1=(0.5, 0.5, inf)))
        model.add(g.Discretisation(p1=(0.005,) * 3))
        model.add(g.PMLThickness(thickness=6))
        dg = g.SubGridDGTD((0.07, 0.07, 0), (0.43, 0.43, inf), interface_matching="none")
    else:
        dg = g.DGTDDomain(p1=(0, 0, 0), p2=(0.5, 0.5, inf))
        dg.add(g.PMLThickness(thickness_m=0.065))
    model.add(dg)
    dg.add(g.DGTDMesh(max_frequency=1.55e9, geometry_order=2))
    dg.add(g.DGTDSolver(field_order=2, rcs_incident_floor_db=-32))
    if copper:
        dg.add(g.SurfaceImpedance(id="wall", preset="copper", fit_frequency_range=(0.3e9, 3e9)))
    else:
        dg.add(g.SurfaceImpedance(id="wall", resistance=188.0))
    dg.add(g.Cylinder(p1=(0.25, 0.25, 0), p2=(0.25, 0.25, inf), r=RADIUS, material_id="wall"))

    dg.add(g.Waveform(wave_type="ricker", amp=1, freq=FREQUENCY, id="wave"))
    dg.add(
        g.DiscretePlaneWaveAngles(
            p1=(0.18, 0.18, inf),
            p2=(0.32, 0.32, inf),
            theta=90,
            phi=0,
            psi=90 if mode == "TM" else 0,
            waveform_id="wave",
        )
    )
    dg.add(g.NTFFSurface(p1=(0.115, 0.115, inf), p2=(0.385, 0.385, inf), id="box"))
    dg.add(g.NTFFFrequencyTransform(surface_id="box", id="s", frequencies=[FREQUENCY]))
    dg.add(g.NTFFFarField(theta=90, phi=ANGLES, transform_id="s", outputs=["scattering_width"]))
    return model


def analytic_width(mode, impedance):
    """Outgoing cylindrical harmonics for exp(+i omega t), width in metres."""
    k = 2 * np.pi * FREQUENCY / c
    x = k * RADIUS
    eta = impedance * np.sqrt(epsilon_0 / mu_0)
    # k*a = 0.553, so terms at |n| = 15 are negligible.
    n = np.arange(-15, 16)
    if mode == "TM":
        amplitude = (jv(n, x) + 1j * eta * jvp(n, x)) / (hankel2(n, x) + 1j * eta * h2vp(n, x))
    else:
        amplitude = (jvp(n, x) - 1j * eta * jv(n, x)) / (h2vp(n, x) - 1j * eta * hankel2(n, x))
    angles = np.deg2rad(ANGLES)[:, None]
    return 4 / k * abs(np.exp(1j * angles * n) @ amplitude) ** 2
