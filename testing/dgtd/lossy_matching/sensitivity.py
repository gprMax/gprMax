"""Linearize both finite-box probe residuals for a second, joint fit."""

import h5py
import numpy as np

from gprMax import config

from . import pulse


def measure(cache, er, column, gpu=None):
    """One-sided perturbations of C and B on four Yee layers."""
    dx = 0.003
    se = 0.01
    frequency = 1.5e9
    folder = cache / "sense"
    folder.mkdir(exist_ok=True)
    path = folder / f"{er}_10_{column}"
    if not path.with_suffix(".h5").exists():
        dt = dx / (np.sqrt(3) * config.c)
        travel = 27 * dx * np.sqrt(er) / config.c
        steps = 1 + int(np.ceil((2 * np.sqrt(2) / frequency + travel) / dt))
        rows = np.ones((4, 4))
        rows[0, ::2] = 0.5
        if 0 <= column < 8:
            rows[column // 2, 3 * (column % 2)] += 1e-4
        n = None if column == -2 else 0 if column == -1 else 4
        transverse = tuple(1e-4 * np.eye(3)[column - 8]) if column >= 8 else None
        candidate = (rows, transverse) if n else None
        pulse._run(path, gpu, er, se, dx, frequency, steps, n, candidate=candidate)
    with h5py.File(path.with_suffix(".h5")) as h:
        return np.stack([h[f"rxs/rx{i}/Ez"][:] for i in (1, 2)])


def residual_gram(cache, er, angular=False):
    """Frequency-weight the linearized pulse to fit several bandwidths.

    These are training weights on the measured spectra, not extra simulations.
    Limit spectral reweighting above 5 GHz to avoid amplifying the noise floor.
    """
    reference = measure(cache, er, -2)
    whitney = measure(cache, er, -1)
    columns = [(measure(cache, er, i) - whitney) / 1e-4 for i in range(11 if angular else 8)]
    signals = np.stack([whitney - reference, *columns], axis=-1)
    dt = 0.003 / (np.sqrt(3) * config.c)
    freq = np.fft.rfftfreq(reference.shape[1], dt) * 1e-9
    centers = np.array([0.75, 1.05, 1.35, 1.5, 1.8, 2.1, 2.3])
    weights = np.exp((1 / 1.5**2 - 1 / centers[:, None, None] ** 2) * np.minimum(freq, 5) ** 2)
    z = np.fft.rfft(signals, axis=1)[None] * weights[..., None]
    z = z / np.linalg.norm(z[..., 0], axis=-1)[..., None, None]
    return (z.conj().swapaxes(-1, -2) @ z).real
