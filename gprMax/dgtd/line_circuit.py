"""Passive circuits for finite-radius lines and fitted sheet fluxes."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import quad
from scipy.signal import residue
from scipy.special import beta

from gprMax.network_ports import RationalNetworkModel


@lru_cache(maxsize=128)
def profile(ratio):
    """Match the first three radial moments of a uniform disk in u=(r/B)^2."""
    j = np.arange(3)
    d = ratio**2
    coeff = np.linalg.solve(beta(1 + j[:, None] + j, 4), d**j / (j + 1))
    q = Polynomial(coeff) * Polynomial([1, -1]) ** 3
    total = q.integ()
    primitive = Polynomial(total.coef[1:]).integ()
    potential = (primitive(1) - primitive) / 2
    integral = potential.integ() / 2

    def difference(u, index):
        log = np.log(max(u, d))
        target = (
            min(u / d, 1.0),
            (max(0, 1 - u / d) - log) / 2,
            u * (1 - log) / 4 - (u**2 / d if u < d else d) / 8,
        )
        proxy = (total, potential, integral)[index]
        return (target[index] ** 2 - proxy(u) ** 2) / (2 if index == 1 else 2 * u)

    moments = tuple(
        quad(difference, 0, 1, args=(i,), points=[d], epsabs=1e-14, limit=150)[0]
        for i in range(3)
    )
    return q, moments


@dataclass(frozen=True)
class Correction:
    series_l: float
    parallel_l: float
    parallel_c: float

    @classmethod
    def build(cls, radius, support, length, epsilon, mu):
        _, (d0, d1, d2) = profile(radius / support)
        if min(d0, d1, d2) <= 0 or d0 * d2 <= d1**2:
            raise ValueError(
                "The requested line radius leaves insufficient room for passive compensation. "
                "Use a smaller physical radius if appropriate or supply a fitted gap."
            )
        scale = mu * length / (2 * np.pi)
        lp = scale * d1**2 / d2
        return cls(scale * d0 - lp, lp, support**2 * epsilon * mu * d2 / (d1 * lp))

    def impedance(self, s):
        return s * (
            self.series_l
            + self.parallel_l / (1 + s**2 * self.parallel_l * self.parallel_c)
        )

    def combine(self, load):
        """Return the admittance seen by the field and the voltage observation.

        With z=s*t, Zc=P/Q and Y=N/D, the current and the voltage across
        the original load have the same denominator DQ+NP. Each current
        pole state thus also supplies its contribution to the load voltage.
        A scalar load is a series resistance, including an ideal voltage drive.
        """
        t = np.sqrt(self.parallel_l * self.parallel_c)
        z = Polynomial([0, 1])
        q = 1 + z**2
        p = z * (self.series_l * q + self.parallel_l) / t
        return _combine(load, t, p, q)


@dataclass(frozen=True)
class SheetFlux:
    """Instantaneous upwind trace term. The external impedance remains unchanged."""

    resistance: float

    def combine(self, load):
        if not isinstance(load, RationalNetworkModel):
            return RationalNetworkModel(
                "sheet", conductance=1 / (load + self.resistance)
            ), None
        # Scale the polynomial variable by a characteristic circuit time.
        rate = max(
            [abs(pole) for pole in load.poles]
            + ([1 / (load.capacitance * self.resistance)] if load.capacitance else [0])
        )
        return _combine(
            load,
            1 / (rate or 1),
            Polynomial([self.resistance]),
            Polynomial([1]),
            sheet=True,
        )


def _combine(load, t, p, q, *, sheet=False):
    """Fit Y/(1 + Z*Y) exactly by partial fractions in z = s*t."""
    z = Polynomial([0, 1])
    if isinstance(load, RationalNetworkModel):
        name = load.ID
        if load.allow_active:
            raise ValueError("An active network needs a DGTD volume gap")
        # Combine duplicate parallel branches before polynomial multiplication.
        terms = {}
        for pole, value in zip(load.poles, load.residues):
            terms[pole] = terms.get(pole, 0) + value
        n, d = load.conductance + z * (load.capacitance / t), Polynomial([1])
        for pole, value in terms.items():
            if value:
                factor = z - pole * t
                n, d = n * factor + value * t * d, d * factor
        if not np.any(n.coef):
            return load, None
    else:
        name = "finite_radius"
        n, d = Polynomial([1]), Polynomial([float(load)])
    top, bottom = n * q, d * q + n * p

    def real(poly):
        a = poly.coef[::-1]
        if abs(a.imag).max() > 1e-10 * abs(a).max() or not np.isfinite(a).all():
            raise ValueError(
                "Ill-conditioned DGTD line/load combination. Use a named gap."
            )
        return a.real

    values, poles, direct = residue(real(top), real(bottom), tol=0)
    if len(direct) > int(sheet) or not np.isfinite([values, poles]).all():
        raise ValueError("Unresolved line admittance. Use a named gap.")
    if len(poles) > 1:
        dist = abs(poles[:, None] - poles)
        np.fill_diagonal(dist, np.inf)
        if np.any(dist.min(axis=1) < 1e-9 * np.maximum(abs(poles), 1e-15)):
            raise ValueError("Repeated line/load poles require a named gap")
    # A lossless load has imaginary-axis poles. Retain only roundoff-sized
    # shifts of such poles, never reflect an unstable root into the left half-plane.
    if np.any(poles.real > 1e-10 * np.maximum(abs(poles), 1e-15)):
        raise ValueError("Non-passive DGTD line/load combination. Use a named gap.")
    poles = np.minimum(poles.real, 0) + 1j * poles.imag
    conductance = float(direct[0]) if len(direct) else 0.0
    model = RationalNetworkModel(
        name,
        conductance=conductance,
        poles=tuple(poles / t),
        residues=tuple(values / t),
    )
    if sheet:
        # V_sheet = V_free - R_flux * I_load uses the measured current directly.
        s = (0.1 + 1j) * np.geomspace(1e-6, 10.0, 24)
        actual = conductance + np.sum(values / (s[:, None] - poles), axis=1)
        if not np.allclose(actual, top(s) / bottom(s), rtol=1e-7, atol=1e-10):
            raise ValueError(
                "Ill-conditioned sheet/network pole expansion. Use a volume gap."
            )
        return model, None
    if not isinstance(load, RationalNetworkModel):
        return model, None
    # At an admittance pole, D/N is the voltage/current residue ratio.
    # A common zero can hide a voltage state from the current realization.
    if np.any(abs(n(poles)) <= 1e-12 * Polynomial(abs(n.coef))(abs(poles))):
        raise ValueError("Degenerate line/network resonance. Use a named gap.")
    voltage = d(poles) / n(poles)
    direct = (
        real(d * q)[0] / real(bottom)[0] if (d * q).degree() == bottom.degree() else 0.0
    )
    # Check both transfer functions away from physical poles.
    s = (0.1 + 1j) * np.geomspace(1e-6, 10.0, 24)
    basis = values / (s[:, None] - poles)
    for actual, expected in (
        (basis.sum(axis=1), top(s) / bottom(s)),
        (direct + basis @ voltage, (d * q)(s) / bottom(s)),
    ):
        if not np.allclose(actual, expected, rtol=1e-7, atol=1e-10):
            raise ValueError(
                "Ill-conditioned line/network pole expansion. Use a named gap."
            )
    return model, (direct, voltage)
