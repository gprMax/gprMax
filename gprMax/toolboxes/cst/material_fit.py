"""Fit passive DGTD material laws to CST's positive-loss data over the saved band."""

import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.optimize import least_squares, nnls

# Relative complex error across all supplied samples. Resolve weak loss separately.
MAX_ERROR = 0.02
MAX_LOSS_ERROR = 0.10


def _basis(model, s, frequencies, damping):
    """Normalise frequency to the geometric band centre for conditioning."""
    if model == "debye":
        return frequencies / (s + frequencies)
    if model == "lorentz":
        return frequencies**2 / (s**2 + 2 * s * damping + frequencies**2)
    return 1 / (s * (s + frequencies))


def _candidate(model, s, target, scale, rates, damping=()):
    """Start with a nonnegative linear solve, then refine the active poles only."""
    rates, damping = np.asarray(rates), np.asarray(damping)
    static = np.column_stack((np.ones(len(s)), 1 / s))
    basis = np.column_stack((static, _basis(model, s[:, None], rates, damping)))

    def stack(x):
        return np.concatenate((x.real, x.imag)) * (
            scale if x.ndim == 1 else scale[:, None]
        )

    amps, _ = nnls(stack(basis), stack(target - 1), maxiter=500)
    poles = np.flatnonzero(amps[2:] > 0)
    # Try the dominant term first. A single measured relaxation often falls
    # between two grid rates and otherwise becomes two almost identical poles.
    contribution = abs(basis[:, 2:] * amps[2:]).max(axis=0)
    poles = poles[np.argsort(-contribution[poles])[:6]]

    def refine(poles):
        n = len(poles)
        p = np.r_[amps[:2], amps[2:][poles], np.log(rates[poles])]
        if model == "lorentz":
            p = np.r_[p, np.log(damping[poles] / rates[poles])]

        def unpack(x):
            r = np.exp(x[2 + n : 2 + 2 * n])
            d = r * np.exp(x[2 + 2 * n :]) if model == "lorentz" else None
            values = 1 + static @ x[:2] + _basis(model, s[:, None], r, d) @ x[2 : 2 + n]
            return values, r, d

        if n:
            lower = np.r_[np.zeros(2 + n), np.full(n, np.log(abs(s).min() / 100))]
            upper = np.r_[
                np.full(2 + n, np.inf), np.full(n, np.log(abs(s).max() * 100))
            ]
            if model == "lorentz":
                lower, upper = (
                    np.r_[lower, np.full(n, -16.0)],
                    np.r_[upper, np.full(n, -1e-7)],
                )
            p = least_squares(
                lambda x: stack(unpack(x)[0] - target),
                p,
                bounds=(lower, upper),
                x_scale="jac",
                max_nfev=350,
                ftol=1e-12,
                gtol=1e-12,
                xtol=1e-12,
            ).x
        values, r, d = unpack(p)
        return values, p[0] + 1, p[1], p[2 : 2 + n], r, d

    for n in range(1, min(3, len(poles))):
        simple = refine(poles[:n])
        if _errors(simple[0], target)[0] <= 0.25:
            return simple
    return refine(poles)


def _errors(values, target):
    loss = np.maximum(-target.imag, 0.01 * abs(target))
    error = float(np.max(abs(values - target) / abs(target)))
    loss_error = float(np.max(abs((values - target).imag) / loss))
    return max(error / MAX_ERROR, loss_error / MAX_LOSS_ERROR), error, loss_error


def _best_fit(s, target, scale, magnetic, source):
    rates = np.geomspace(abs(s).min() / 10, abs(s).max() * 10, 33)
    candidates = [("debye", [] if magnetic else rates, [])]
    if not magnetic and source != "ConstTanD":
        candidates.append(("drude", rates, []))
        # Seed resonances at the sampled loss peaks and across the band.
        seeds = np.unique(
            np.r_[
                np.geomspace(abs(s).min() / 2, abs(s).max() * 2, 16),
                abs(s)[np.argsort(-target.imag)[-4:]],
            ]
        )
        candidates.append(
            ("lorentz", np.tile(seeds, 2), np.r_[0.03 * seeds, 0.3 * seeds])
        )
    best = None
    for kind, grid, widths in candidates:
        values, base, conductivity, amps, r, d = _candidate(
            kind, s, target, scale, grid, widths
        )
        score, error, loss_error = _errors(values, target)
        if best is None or score < best[0]:
            best = score, error, loss_error, kind, base, conductivity, amps, r, d
        if score < 1e-7 or (
            kind == "debye" and score <= 1 and np.all(np.diff(target.real) <= 0)
        ):
            break
    return best


def fit_samples(frequency, target, weight, *, magnetic=False, source="table"):
    """Return a JSON-safe material description and measured fit errors.

    Every electric pole has a nonnegative strength. Magnetic dispersion is
    limited to a constant permeability and a conductivity in the DGTD kernel.
    """
    f = np.asarray(frequency, float)
    target = np.asarray(target, complex)
    weight = np.asarray(weight, float)
    if (
        len(f) < 2
        or not np.isfinite([f, target, weight]).all()
        or min(f) <= 0
        or min(weight) <= 0
        or np.any(np.diff(f) <= 0)
        or np.any(target.imag > 0)
        or np.any(abs(target) == 0)
    ):
        raise ValueError(
            "Expected distinct positive frequencies, positive weights and finite passive samples"
        )
    centre = np.sqrt(f.min() * f.max())
    w0 = 2 * np.pi * centre
    s = 1j * f / centre
    loss = np.maximum(-target.imag, 0.01 * abs(target))
    scale = np.tile(np.sqrt(weight / weight.max()), 2) / np.r_[abs(target), loss]
    static = -target.imag * f / centre
    if (
        target.real[0] >= 1
        and np.all(target.real == target.real[0])
        and np.allclose(static, static[0], atol=0, rtol=1e-12)
    ):
        # A table of a constant dielectric or fixed conductivity needs no
        # fit. Preserve exact zeroes to avoid introducing fictitious losses.
        base, conductivity, amps = target.real[0], static[0], ()
        score, error, loss_error = _errors(base + conductivity / s, target)
    else:
        score, error, loss_error, kind, base, conductivity, amps, r, d = _best_fit(
            s, target, scale, magnetic, source
        )
    if not np.isfinite(score) or score > 1:
        raise ValueError(
            f"No accurate passive DGTD {'magnetic' if magnetic else 'electric'} fit "
            f"(complex error {error:.3%}, scaled loss error {loss_error:.3%}). "
            "Check the frequency range, material units and loss convention."
        )
    report = dict(
        source=source,
        samples=len(f),
        frequency_hz=[float(f.min()), float(f.max())],
        max_relative_error=error,
        max_scaled_loss_error=loss_error,
    )
    if magnetic:
        return dict(
            mr=float(base), sm=float(conductivity * w0 * mu_0), magnetic_fit=report
        )
    params = dict(
        er=float(base), se=float(conductivity * w0 * epsilon_0), electric_fit=report
    )
    if len(amps):
        poles = dict(model=kind, poles=len(amps))
        if kind == "drude":
            poles.update(
                omega=(np.sqrt(amps) * centre).tolist(), alpha=(r * w0).tolist()
            )
        elif kind == "debye":
            poles.update(er_delta=amps.tolist(), tau=(1 / (w0 * r)).tolist())
        else:
            poles.update(
                er_delta=amps.tolist(),
                omega=(r * centre).tolist(),
                delta=(d * w0).tolist(),
            )
        params["dispersion"] = poles
    return params
