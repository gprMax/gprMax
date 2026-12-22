"""Check planar reflection by solving the staggered equations on a finite strip."""

import numpy as np
import pytest

from gprMax.dgtd.matching import BROADBAND, SPATIAL
from testing.dgtd.lossy_matching.planar import Planar, clock, maps, medium


def _fine_readout(t, gamma, rows, sample):
    """Solve one quasi-periodic Verlet period with the supplied DG radiation load."""
    n, alpha = clock(t, gamma, rows)
    assert n == len(sample["dg"])
    c, m, r, _ = rows[0]
    h = t / n
    # The limiting absorption used to select outgoing modes belongs to the
    # fast response only. Recover the real-frequency Yee normalization below.
    phase = (sample["w"] + 1e-8j) * t
    z = np.exp(-1j * phase)
    k = np.arange(n)
    phi = (phase + 2 * np.pi * k) / n
    # DG maps integer electric traces to half-integer magnetic currents.
    analysis = np.exp(1j * np.outer(phi, k)) / n
    synthesis = np.exp(-1j * np.outer(k + 0.5, phi))
    load = np.einsum("kl,lab,lj->kajb", synthesis, sample["dg"], analysis).reshape(2 * n, 2 * n)

    # Solve E[k+1] - E[k] with midpoint loss. Integrate H[k+1/2] - H[k-1/2]
    # by summing its increments and imposing the same end-to-start phase.
    eye = np.eye(2)
    shift = np.eye(n, k=1, dtype=complex)
    shift[-1, 0] = z
    derivative = np.kron((shift - np.eye(n)) / h + gamma * (shift + np.eye(n)) / 2, eye)
    integral = np.kron(np.tri(n) + 1 / (z - 1), eye)
    impulse = np.zeros((2 * n, 2), complex)
    impulse[:2] = t * np.cos(phase / 2) * eye / m
    extra = alpha * impulse / (c * h)
    stiffness = eye / m + np.diag([0, r * sample["q2"]])
    magnetic = -h * integral @ np.kron(np.eye(n), stiffness) - load
    edge = np.linalg.solve(c * derivative - magnetic, integral @ impulse + magnetic @ extra)
    tangential = integral @ (impulse - h * (edge + extra) / m)
    read = tangential - alpha * (derivative @ edge) / m
    # The two slow half impulses differ by a known phase. Publish the
    # filtered H between them, with the same adjoint as the applied kick.
    norm = (
        eye / m
        - 2 * alpha * eye / (m * m * c)
        + (alpha / (m * c)) ** 2 * (stiffness + sample["gram"])
    )
    center = (read[:2] + read[-2:] / z) / 2 + 0.5j * t * np.sin(phase / 2) * norm
    return center * (2 * np.sin(phase / 2) / t) / sample["h"]


def _strip(t, gamma, rows, sample, port):
    """Solve TM and TE simultaneously, retaining both normal Yee components."""
    length = 8
    coeff = np.ones((length + 1, 4))
    coeff[: len(rows)] = rows
    c, m, r, b = coeff.T
    x, q = sample["x"], np.sqrt(sample["q2"])
    adm = np.diag(sample["adm"])
    phase = np.exp(-0.5j * sample["w"] * t)
    dh = (phase - 1 / phase) / t
    de = dh + gamma * (phase + 1 / phase) / 2
    # Row j holds E_t, H_t, E_n, H_n at j+1, j+1/2, j+1/2, j+1.
    state = np.eye(6 * length, dtype=complex).reshape(length, 6, -1)
    e, v, ex, hn = state[:, :2], state[:, 2:4], state[:, 4:5], state[:, 5:]
    tm, te = np.eye(2)[:, :, None]
    eq = np.empty_like(state)
    eq[:-1, :2] = de * c[1:-1, None, None] * e[:-1] - v[1:] + v[:-1] + 1j * q * te * hn[:-1]
    eq[:, 4:5] = de * ex - 1j * q * b[:-1, None, None] * v[:, :1]
    eq[:, 5:] = dh * hn + 1j * q * r[1:, None, None] * e[:, 1:2]
    eq[1:, 2:4] = dh * m[1:-1, None, None] * v[1:] - e[1:] + e[:-1] - 1j * q * tm * ex[1:]
    if port is None:
        eq[0, 2:4] = v[0] - np.exp(0.5j * x) * adm @ e[0]
    else:
        eq[0, 2:4] = v[0] - port @ (e[0] + 1j * q * tm * ex[0])

    # Inject one incident mode per column. Fit both amplitudes back to x=0
    # using planes beyond the matching rows, including attenuation in x.
    eq[-1, :2] = v[-1] + np.exp(-0.5j * x) * adm @ e[-1]
    rhs = np.zeros((length, 6, 2), complex)
    rhs[-1, :2] = 2 * np.cos(x / 2) * np.exp(-1j * length * x) * adm
    solution = np.linalg.solve(eq.reshape(6 * length, -1), rhs.reshape(-1, 2)).reshape(length, 6, 2)
    probes = np.arange(5, 9)
    modes = np.exp(1j * x * probes[:, None] * [-1, 1])
    fit = np.linalg.lstsq(modes, solution[probes - 1, :2].reshape(len(probes), 4), rcond=None)[0]
    incident, reflected = fit.reshape(2, 2, 2)
    np.testing.assert_allclose(incident, np.eye(2), atol=1e-11, rtol=0)
    gain = np.sqrt(sample["adm"].real)
    return gain[:, None] * reflected / gain[None, :]


@pytest.mark.unit
@pytest.mark.parametrize("er,se,theta", [(1, 0, 45), (1, 0.01, 65), (4, 0.05, 0), (16, 0.1, 55)])
def test_planar_reflection_against_staggered_strip(er, se, theta):
    dx = 0.003
    t, gamma = medium(er, se, dx)
    data = maps(er, se, dx, points=[("test", 8, theta, 24)])
    sample = {key: value[0] for key, value in data.items()}
    assert sample["x"].imag >= 0
    # A passive DG half-space cannot supply power at any fine harmonic.
    # Centering the trace at the H sample changes sign above the fine Nyquist.
    dg = sample["dg"]
    phi = (sample["w"] * t + 2 * np.pi * np.arange(len(dg))) / len(dg)
    power = (dg + dg.conj().swapaxes(1, 2)) * np.cos(phi / 2)[:, None, None] / 2
    assert np.linalg.eigvalsh(power).min() >= -1e-12
    uniform = np.ones((1, 4))
    np.testing.assert_allclose(_strip(t, gamma, uniform, sample, None), 0, atol=1e-11)
    # E_t(0)=0 leaves just the normal E and the exterior E_t in Faraday.
    wall = np.eye(2) * 1j / sample["h"]
    np.testing.assert_allclose(
        _strip(t, gamma, uniform, sample, wall), -np.eye(2), atol=1e-11, rtol=0
    )
    for rows in (SPATIAL, BROADBAND):
        _, alpha = clock(t, gamma, rows)
        if er == 1:
            assert alpha > 0
        port = _fine_readout(t, gamma, rows, sample)
        expected = _strip(t, gamma, rows, sample, port)
        actual = Planar(t, gamma, data).reflection(rows)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)


@pytest.mark.unit
@pytest.mark.parametrize("n", [3, 4])
def test_ladder_sensitivities_and_reciprocity(n):
    from testing.dgtd.lossy_matching.ladder import Ladder, filter_ratio
    from testing.dgtd.lossy_matching.planar import wave

    t, gamma = medium(4, 0.01, 0.003)
    points = [("check", 7, 0, 0), ("check", 9, 44, 19)]
    data = maps(4, 0.01, 0.003, points=points)
    model = Ladder(Planar(t, gamma, data), points, n)
    x = np.linspace(-0.008, 0.012, model.count)
    rows, s = model.unpack(x)
    assert filter_ratio(t, rows, s) < 1
    assert clock(t, gamma, rows)[1] == 0
    reflection, jac = model.response(x)
    power, grad = model.power(x)
    np.testing.assert_allclose((abs(reflection) ** 2).sum(axis=1), power)
    # Equation 38 in the Cartesian basis. Project the trace and return
    # separately, then solve using the original harmonic condensation.
    for j, point in enumerate(points):
        ky, kz = wave(t, gamma, *point[1:])[3:5]
        y, z = 2 * np.sin(np.array([ky, kz]) / 2)
        q2 = y * y + z * z
        along = np.outer([y, z], [y, z])
        cart = (
            np.eye(2)
            + s[0] * along
            + s[1] * (q2 * np.eye(2) - along)
            + s[2] * (y * y - z * z) * np.diag([1, -1])
        )
        basis = np.array([[y, -z], [z, y]]) / np.sqrt(q2) if q2 else np.eye(2)
        transform = basis.T @ cart @ basis
        data["dg"][j] = transform.T @ data["dg"][j] @ transform
    np.testing.assert_allclose(Planar(t, gamma, data).reflection(rows), reflection, atol=2e-13)
    for i, dx in enumerate(1e-6 * np.eye(len(x))):
        fd = (model.response(x + dx)[0] - model.response(x - dx)[0]) / 2e-6
        np.testing.assert_allclose(jac[i], fd, rtol=1e-6, atol=3e-9)
        slope = (model.power(x + dx)[0] - model.power(x - dx)[0]) / 2e-6
        np.testing.assert_allclose(grad[i], slope, rtol=1e-6, atol=1e-9)
