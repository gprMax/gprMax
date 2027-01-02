"""Check the Verlet material solve against physical polarization and current."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.bulk import BulkMedia
from gprMax.materials import DispersiveMaterial, Material


def _electric_generator(m, eps0, drive):
    # State (E, P1, J1, P2, J2, 1). Debye needs no separate current state.
    a = np.zeros((6, 6))
    for i, p in enumerate((1, 3)):
        if m.type == "debye":
            a[p, [0, p]] = np.array([eps0 * m.deltaer[i], -1]) / m.tau[i]
        else:
            w2 = (2 * np.pi * m.tau[i]) ** 2
            a[p, p + 1] = 1
            if m.type == "lorentz":
                a[p + 1, [0, p, p + 1]] = [w2 * eps0 * m.deltaer[i], -w2, -2 * m.alpha[i]]
            else:
                a[p + 1, [0, p + 1]] = [w2 * eps0, -m.alpha[i]]
    a[0, [0, -1]] = [-m.se, drive]
    a[0] = (a[0] - a[1] - a[3]) / (eps0 * m.er)
    return a


@pytest.mark.parametrize("law", ["debye", "lorentz", "drude"])
def test_two_pole_verlet_midpoint_and_second_order_decay(law):
    eps0, mu0 = 0.5, 2.0
    air, cell = Material(0, "air"), Material(1, "cell")
    m = DispersiveMaterial(2, law)
    m.type, m.poles, m.er, m.mr, m.se, m.sm = law, 2, 2.4, 1.6, 0.36, 2.8
    m.tau = [0.13, 1.2] if law == "debye" else [0.55, 1.3]
    m.deltaer, m.alpha = [0.9, 0.3], [0.2, 0.7]
    cell.directional_materials = (air, m, air)
    mesh = {"tet_names": ["cell"], "tet_group": [0]}
    bulk = BulkMedia(mesh, SimpleNamespace(materials={}), [cell], eps0, mu0)
    cpu = OpenMP(1)
    initial = np.array([0.2, 0.8, -0.7, -0.3, 0.6, 0.9])
    curl = np.array([0, 0.4, 0, 0, -0.3, 0])
    # The Maxwell kernel supplies scalar mass and loss before the axis correction.
    ie, im, ge, gm, _ = bulk.medium[0]
    drive, loss = np.repeat([ie, im], 3) * curl, np.repeat([ge, gm], 3)
    end = 0.4
    a = _electric_generator(m, eps0, curl[1])
    start = np.array([initial[1], 0, 0, 0, 0, 1])
    steady = curl[4] / m.sm
    exact_e = (expm(end * a) @ start)[0]
    exact_h = steady + (initial[4] - steady) * np.exp(-end * m.sm / (mu0 * m.mr))
    errors = []
    for steps in (16, 32, 64):
        dt = end / steps
        u, rhs = initial.copy(), cpu.zeros(6)
        electric, magnetic, (history,) = bulk.bind_verlet(cpu, SimpleNamespace(n=1), u, rhs, dt)
        shear = cpu.verlet_stage(u, rhs, u.size)
        for _ in range(steps):
            for is_h, actions in ((True, magnetic), (False, electric), (True, magnetic)):
                rhs[:] = drive - loss * u
                for update in actions:
                    update()
                shear(is_h, dt / 2 if is_h else dt)
        np.testing.assert_array_equal(u[[0, 2, 3, 5]], initial[[0, 2, 3, 5]])
        step = np.linalg.solve(np.eye(6) - 0.5 * dt * a, np.eye(6) + 0.5 * dt * a)
        expected = np.linalg.matrix_power(step, steps) @ start
        np.testing.assert_allclose(u[1], expected[0], rtol=0, atol=2e-14)
        np.testing.assert_allclose(eps0 * m.er * history[::2], expected[[1, 3]], rtol=0, atol=2e-14)
        # Two magnetic half steps per electric step.
        z = dt * m.sm / (4 * mu0 * m.mr)
        expected_h = steady + (initial[4] - steady) * ((1 - z) / (1 + z)) ** (2 * steps)
        np.testing.assert_allclose(u[4], expected_h, rtol=0, atol=2e-14)
        errors.append([abs(u[1] - exact_e), abs(u[4] - exact_h)])
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.03)
