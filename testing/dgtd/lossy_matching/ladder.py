"""Exact sensitivities of the lossy P2 ladder for the zero-filter branch.

The fast radiation is cached. Differentiate the two by two response, including
both appearances of the reciprocal transverse map, before reducing to power.
"""

import numpy as np
from scipy.optimize import minimize

from .planar import TE, TM, WHITNEY, I, inverse, lift, wave


def transformer(sy, sz):
    """Equation 38 in the local TM, TE coordinates after stagger removal."""
    q2 = sy**2 + sz**2
    diff = sy**2 - sz**2
    a = np.divide(diff, q2, out=np.zeros_like(q2), where=q2 != 0)
    anisotropy = a[:, None, None] * np.stack(
        [diff, -2 * sy * sz, -2 * sy * sz, -diff], axis=-1
    ).reshape(-1, 2, 2)
    return np.stack([q2[:, None, None] * TM, q2[:, None, None] * TE, anisotropy])


def filter_ratio(t, rows, s):
    """Actual planar absolute row sum for the exchange ramp, using a finite Fourier series."""
    c, m, r, _ = rows[0]
    k = 2 * np.pi * np.fft.fftfreq(12)
    y, z = np.meshgrid(k, k)
    sy, sz = 2 * np.sin(y / 2), 2 * np.sin(z / 2)
    q = np.stack([sy, sz], axis=-1)
    along = q[..., None] * q[..., None, :]
    across = (sy**2 + sz**2)[..., None, None] * I - along
    a, b, d = s
    transform = I + a * along + b * across + d * (sy**2 - sz**2)[..., None, None] * (TM - TE)
    g0, gpi = lift()
    gram = g0 * I + (gpi - g0) / 4 * (sz[..., None, None] ** 2 * TM + sy[..., None, None] ** 2 * TE)
    symbol = (I / m + r * across + transform @ gram @ transform) / c
    # Restore the y/z offsets of staggered electric components before the FFT.
    phase = np.exp(0.5j * np.stack([y, z], axis=-1))
    symbol = symbol * phase[..., None] * phase[..., None, :].conj()
    bound = abs(np.fft.ifft2(symbol, axes=(0, 1))).sum(axis=(0, 1, 3)).max()
    return bound * t**2 / np.pi**2


class Ladder:
    def __init__(self, p, points, n, transverse=True):
        self.p = p
        self.n = n
        self.geometric = np.ones((n, 4))
        self.geometric[0] = WHITNEY[0]
        # C has a free total, B has zero net change. H masses stay geometric.
        self.count = 2 * n - 1 + 3 * int(transverse)
        columns = np.eye(self.count)
        self.dc = columns[:n, :, None, None, None]
        self.db = np.vstack([columns[n : 2 * n - 1], -columns[n : 2 * n - 1].sum(axis=0)])[
            :, :, None, None, None
        ]
        self.transverse = transverse
        k = np.array([wave(p.t, p.gamma, *case[1:])[3:5] for case in points])
        self.dt = transformer(*(2 * np.sin(k.T / 2)))
        self.series = 1j * p.q2 / p.e * TM
        self.e_phase = np.exp(-1j * p.x * n)
        self.h_phase = np.exp(-1j * p.x * (n - 0.5))

    def unpack(self, x):
        n = self.n
        rows = self.geometric.copy()
        rows[:, 0] += x[:n]
        rows[:-1, 3] += x[n : 2 * n - 1]
        rows[-1, 3] -= x[n : 2 * n - 1].sum()
        return rows, x[-3:] if self.transverse else np.zeros(3)

    def response(self, x):
        p = self.p
        rows, s = self.unpack(x)
        c = rows[0, 0]
        transform = I + np.einsum("i,iwab->wab", s, self.dt)
        # In this P2 calibration the exchange ramp is identically zero.
        # Check the actual ramp separately for each fitted candidate.
        left = transform[:, None] @ p.load
        right = p.load @ transform[:, None]
        stiffness = I + 0.5 * p.q2 * TE
        poles = inverse(p.lam * I + (left @ transform[:, None] - stiffness[:, None]) / c)
        Q = (p.weight * poles).sum(axis=1)
        y = 1j / p.h * (I + Q / c)
        dy = np.zeros((self.count, *y.shape), complex)
        dy[0] = -1j / (p.h * c**2) * (p.weight * p.lam * (poles @ poles)).sum(axis=1)
        if self.transverse:
            dt = self.dt[:, :, None]
            dload = dt @ right + left @ dt
            dy[-3:] = -1j / (p.h * c**2) * (p.weight * (poles @ dload @ poles)).sum(axis=2)
        for j, (c, m, r, b) in enumerate(rows):
            z = b * self.series
            if j:
                y = y - 1j * (p.e * c * I - r * p.q2 / p.h * TE)
                dy -= 1j * p.e * I * self.dc[j]
                z = z - 1j * m * p.h * I
            # Y_out=(Y_in^-1+Z)^-1. The factored differential also works
            # when the shunt would give a singular intermediate admittance.
            y = y @ inverse(I + z @ y)
            dy = (I - y @ z) @ dy @ (I - z @ y) - (y @ self.series @ y) * self.db[j]
        e, h = self.e_phase, self.h_phase
        solve = inverse(p.y / h + y / e)
        refl = solve @ (p.y * h - y * e)
        jac = -solve @ dy @ (e * I + refl / e)
        return p.scale * refl, p.scale * jac

    def power(self, x):
        r, j = self.response(x)
        return (abs(r) ** 2).sum(axis=1), 2 * (r.conj() * j).real.sum(axis=2)


def fit(model, points):
    """Bound the increase at every training input and reward broadband suppression."""
    x0 = np.zeros(model.count)
    ref = model.p.amplitudes(WHITNEY) ** 2
    # Equation 49 angular weights and an amplitude floor, using Whitney
    # as the common control for both line lengths.
    angular = np.array([1.75 if t == 0 else 1.25 if t >= 60 else 1 for _, _, t, _ in points])
    cost = angular[:, None] ** 2 / (ref + 0.004**2) / ref.size
    last = None

    def power(x):
        nonlocal last
        if last is None or not np.array_equal(x, last[0]):
            last = (x.copy(), *model.power(x))
        return last[1:]

    def objective(x):
        f, df = power(x)
        return np.sum(cost * f) + x @ x, (cost * df).sum(axis=(1, 2)) + 2 * x

    def guard(x):
        return (1 - power(x)[0] / ref).ravel()

    def jac(x):
        return (-power(x)[1] / ref).reshape(len(x), -1).T

    result = minimize(
        objective,
        x0,
        jac=True,
        method="SLSQP",
        bounds=[(-0.09, 0.09)] * (2 * model.n - 1) + [(-0.05, 0.05)] * int(model.transverse) * 3,
        constraints={"type": "ineq", "fun": guard, "jac": jac},
        options={"ftol": 1e-9, "maxiter": 100},
    )
    return result


def robust(model, points, gram=None):
    """Minimize weighted power with one common improvement bound for all inputs."""
    base = model.p.amplitudes(WHITNEY) ** 2
    angles = np.array([1.75 if t == 0 else 1.25 if t >= 60 else 1 for _, _, t, _ in points])
    w = angles[:, None] ** 2 / (base + 0.004**2) / base.size
    n = model.n

    # Express each perturbation in the stored finite-box linearization.
    def vector(x):
        r, s = model.unpack(x)
        v = np.zeros(12)
        v[0] = 1
        v[1 : 1 + 2 * n] = (r - model.geometric)[:, [0, 3]].ravel()
        v[-3:] = s
        return v

    start = np.zeros(model.count)
    jac = np.stack([vector(x) - vector(start) for x in np.eye(model.count)])
    cache = None

    def evaluate(y):
        nonlocal cache
        if cache is not None and np.array_equal(y, cache[0]):
            return cache[1:]
        x = y[:-1] * 0.01
        slack = y[-1]
        p, dp = model.power(x)
        cost = np.sum(w * p) + x @ x - slack
        grad = (w * dp).sum(axis=(1, 2)) + 2 * x
        ratio = (p / base).ravel()
        dr = (dp / base).reshape(len(x), -1)
        if gram is not None:
            v = vector(x)
            gv = gram.reshape(-1, 12, 12) @ v
            pulse = gv @ v
            slope = 2 * jac @ gv.T
            excess = np.maximum(pulse - 0.9, 0)
            cost += pulse.mean() + 20 * excess @ excess
            grad += slope.mean(axis=1) + 40 * slope @ excess
            ratio = np.r_[ratio, pulse]
            dr = np.column_stack([dr, slope])
        guards = 1 - slack - ratio
        derivative = np.vstack([-0.01 * dr, -np.ones_like(ratio)]).T
        cache = (y.copy(), (cost, np.r_[grad * 0.01, -1]), guards, derivative)
        return cache[1:]

    bounds = [(-9.0, 9.0)] * (2 * n - 1) + [(-5.0, 5.0)] * int(model.transverse) * 3 + [(0, 1)]
    res = minimize(
        lambda y: evaluate(y)[0],
        np.r_[start, 0.0],
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints={
            "type": "ineq",
            "fun": lambda y: evaluate(y)[1],
            "jac": lambda y: evaluate(y)[2],
        },
        options={"ftol": 1e-9, "maxiter": 120},
    )
    res.x = res.x[:-1] * 0.01
    return res
