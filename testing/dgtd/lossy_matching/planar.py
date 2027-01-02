"""Full-Courant scattering at a homogeneous conductive Yee/DGTD half-space.

Real transverse Bloch numbers are set by the lossless Yee ray. E varies as
exp(i k.x - i omega t). Length, time and impedance units are dx, dx/v and Z.
The DG lattice is six P2 Kuhn tetrahedra per Yee cell with no slower tiers.
"""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.constants import physical_constants
from scipy.optimize import brentq

from .bloch import admittance

Z0 = physical_constants["characteristic impedance of vacuum"][0]
I = np.eye(2)
TM, TE = np.diag([1, 0]), np.diag([0, 1])
WHITNEY = np.array([[0.5, 1.0, 0.5, 1.0]])


def cases():
    for cpw, (theta, phi) in product(
        [10, 16, 25], [(0, 0), (20, 0), (35, 45), (45, 0), (55, 45), (60, 0)]
    ):
        yield "fit", cpw, theta, phi
    for cpw, (theta, phi) in product(
        [8, 12, 20, 32, 50], [(0, 0), (15, 30), (30, 0), (40, 22.5), (50, -30), (60, 45), (65, 0)]
    ):
        yield "fit", cpw, theta, phi


def medium(er, se, dx):
    return 1 / np.sqrt(3 * er), Z0 * se * dx / np.sqrt(er)


@lru_cache
def lift():
    # Absolute row sum of the shared-edge block on an infinite flat face.
    return tuple(admittance(2, 1, k, 0.0, np.empty(0))[1][1, 1] for k in (0.0, np.pi))


def clock(t, gamma, rows):
    c, m, r, _ = rows[0]
    g0, gpi = lift()
    bound = (1 / m + max(g0, gpi + 4 * r) + 4 * r) / c
    rate = max(9 * (1 + np.sqrt(2)) + gamma, np.sqrt(bound))
    n = 2 * int(np.ceil(t * rate / (2 * 0.75)))
    ramp = np.clip(4 * (bound * t**2 / np.pi**2 - 1), 0.0, 1.0)
    alpha = ramp**2 * (3 - 2 * ramp) * min((t / (2 * np.pi)) ** 2, 1 / bound)
    return n, alpha


def wave(t, gamma, cpw, angle, azimuth):
    theta, phi = np.deg2rad([angle, azimuth])
    u = np.array([np.cos(theta), np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi)])
    w = 2 * np.pi / cpw
    h = 2 * np.sin(0.5 * w * t) / t
    e = h + 1j * gamma * np.cos(0.5 * w * t)
    k = brentq(lambda k: np.sum((2 * np.sin(k * u / 2)) ** 2) - h**2, 0.0, 2.0, xtol=2e-15)
    ky, kz = k * u[1:]
    q2 = np.sum((2 * np.sin(k * u[1:] / 2)) ** 2)
    sx = np.sqrt(e * h - q2)
    x = 2 * np.arcsin(sx / 2)
    return w, h, e, ky, kz, q2, x, np.array([e / sx, sx / h])


def radiation(w, ky, kz, t, gamma, n):
    # Positive infinitesimal in physical frequency selects outgoing modes.
    phase = ((w + 1j * 1e-8) * t + 2 * np.pi * np.arange(n)) / n
    mu = 2 * n * np.sin(phase / 2) / t
    lam = mu * (mu + 1j * gamma * np.cos(phase / 2))
    kappa = np.sqrt(lam)
    dg, gram = admittance(2, 1, ky, kz, kappa)
    return dg * (kappa / mu)[:, None, None], gram


def sample(er, se, dx, case):
    t, gamma = medium(er, se, dx)
    n, _ = clock(t, gamma, WHITNEY)
    w, h, e, ky, kz, q2, x, adm = wave(t, gamma, *case[1:])
    dg, gram = radiation(w, ky, kz, t, gamma, n)
    return {"w": w, "h": h, "e": e, "q2": q2, "x": x, "adm": adm, "dg": dg, "gram": gram}


def maps(er, se, dx, points=None):
    samples = [sample(er, se, dx, c) for c in (points or cases())]
    return {k: np.stack([s[k] for s in samples]) for k in samples[0]}


def inverse(a):
    """Batch inverse of 2 x 2 matrices."""
    x, y, z, w = np.moveaxis(a.reshape(*a.shape[:-2], 4), -1, 0)
    return np.stack((w, -y, -z, x), axis=-1).reshape(a.shape) / (x * w - y * z)[..., None, None]


class Planar:
    def __init__(self, t, gamma, data):
        self.t, self.gamma = t, gamma
        self.n = n = data["dg"].shape[1]
        self.h, self.e, self.q2, self.x = [data[k][:, None, None] for k in ("h", "e", "q2", "x")]
        adm = data["adm"]
        self.y = adm[..., None] * I
        self.scale = np.sqrt(adm.real[:, :, None] / adm.real[:, None, :])
        self.gram = data["gram"]
        wt = (data["w"] + 1j * 1e-8) * t
        self.s2 = np.sin(wt[:, None, None] / 2) ** 2
        phi = (wt[:, None] + 2 * np.pi * np.arange(n)) / n
        mu = 2 * n * np.sin(phi / 2) / t
        self.lam = (mu * (mu + 1j * gamma * np.cos(phi / 2)))[..., None, None]
        self.weight = (np.sin(wt[:, None]) / (2 * n * np.tan(phi / 2)))[..., None, None]
        self.load = 1j * mu[..., None, None] * data["dg"]

    def port(self, rows):
        """Fast-step harmonics and the synchronized, filtered readout of H."""
        c, m, r, b = rows[0]
        n, alpha = clock(self.t, self.gamma, rows)
        if n != self.n:
            raise ValueError("Recompute the radiation maps at the new fine clock")
        d = (I / m + r * self.q2 * TE) / c
        poles = inverse(self.lam * I - d[:, None] + self.load / c)
        dynamic = (self.weight * (1 - alpha * self.lam) ** 2 * poles).sum(axis=1)
        moment = self.s2 * (-2 * alpha * I + alpha**2 * (d + self.gram / c))
        port = (
            I + (moment + dynamic - alpha**2 * (self.weight * self.lam).sum(axis=1) * I) / (c * m)
        ) / m
        return 1j / self.h * (inverse(I - b * self.q2 / (self.h * self.e) * (port @ TM)) @ port)

    def reflection(self, rows):
        y = self.port(rows)
        for c, m, r, b in rows[1:]:
            y = y - 1j * (c * self.e * I - r * self.q2 / self.h * TE)
            y = y @ inverse(I - 1j * (m * self.h * I - b * self.q2 / self.e * TM) @ y)
        # De-embed the incoming and outgoing Yee characteristics to the join.
        e = np.exp(-1j * self.x * len(rows))
        h = np.exp(-1j * self.x * (len(rows) - 0.5))
        return self.scale * (inverse(self.y / h + y / e) @ (self.y * h - y * e))

    def amplitudes(self, rows):
        return np.linalg.norm(self.reflection(rows), axis=1)
