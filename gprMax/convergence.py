"""Shared stopping policy and checkpoint history for FDTD and DGTD."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Convergence:
    """Stop a standalone FDTD or DGTD transient once energy and complex spectra settle.

    Add Convergence to a Scene for either method. Supplying the same policy
    through DGTDSolver remains available for a DG-only configuration.
    TimeWindow is always the upper bound. Frequencies are in Hz, interval
    and min_time in seconds. Both tolerances must hold for consecutive checks.
    """

    dft_tolerance: float = 1e-3
    energy_tolerance: float = 1e-6
    interval: float | None = None
    consecutive: int = 3
    min_time: float = 0.0
    frequencies: tuple[float, ...] = ()

    def __post_init__(self):
        for name in ("dft_tolerance", "energy_tolerance"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be a fraction between zero and one")
        if self.interval is not None and not (np.isfinite(self.interval) and self.interval > 0):
            raise ValueError("Convergence interval must be positive seconds")
        if not np.isfinite(self.min_time) or self.min_time < 0:
            raise ValueError("Convergence min_time must be nonnegative seconds")
        if (
            isinstance(self.consecutive, bool)
            or not isinstance(self.consecutive, (int, np.integer))
            or self.consecutive < 1
        ):
            raise ValueError("Convergence consecutive must be a positive integer")
        f = np.asarray(self.frequencies, dtype=float)
        if f.ndim != 1 or not np.isfinite(f).all() or np.any(f <= 0):
            raise ValueError("Convergence frequencies must be positive frequencies in Hz")
        object.__setattr__(self, "frequencies", tuple(np.unique(f).tolist()))


def _relative_change(norm, previous_norm, difference):
    # Each channel has its own floor at spectral nulls.
    scale = np.maximum(norm, previous_norm)
    floor = np.maximum(1e-12 * scale.max(axis=0), np.finfo(float).tiny)
    return float(np.max(difference / np.maximum(scale, floor)))


class TransientMonitor:
    """Compare independent cumulative spectra and residual energy at each check.

    Solvers supply energy(fields) and spectra(i). Each spectrum has axes
    frequency, channel, component and must remain valid for the next check.
    """

    def device_norms(self):
        """Optional accelerator reductions of current, previous and delta norms."""
        return ()

    def check(self, i, fields):
        energy = self.energy(fields)
        if not np.isfinite(energy):
            raise FloatingPointError("Nonfinite field energy during convergence check")
        self.peak_energy = max(self.peak_energy, energy)
        residual = energy / self.peak_energy if self.peak_energy else 1.0
        change, excited = 0.0, False
        for key, current in self.spectra(i):
            if not np.isfinite(current).all():
                raise FloatingPointError("Nonfinite spectrum during convergence check")
            old = self.previous.get(key)
            norm = np.linalg.norm(current, axis=-1)
            excited |= bool(norm.any())
            if old is None:
                change = np.inf
            else:
                delta = np.linalg.norm(current - old, axis=-1)
                change = max(change, _relative_change(norm, np.linalg.norm(old, axis=-1), delta))
            self.previous[key] = current
        for norm, old_norm, delta, first in self.device_norms():
            excited |= bool(norm.any())
            if first:
                change = np.inf
            else:
                change = max(change, _relative_change(norm, old_norm, delta))

        passed = (
            self.start * self.dt >= self.eligible
            and excited
            and self.peak_energy > 0
            and residual <= self.spec.energy_tolerance
            and change <= self.spec.dft_tolerance
        )
        self.streak = self.streak + 1 if passed else 0
        self.history.append((i * self.dt, energy, residual, change, self.streak))
        self.start = i
        return self.streak >= self.spec.consecutive

    def write(self, group, steps, count, converged):
        group.attrs.update(
            reason="converged" if converged else "time_window",
            requested_samples=steps,
            completed_samples=count,
            eligible_after_s=self.eligible,
            check_interval_s=self.stride * self.dt,
            consecutive=self.spec.consecutive,
            energy_tolerance=self.spec.energy_tolerance,
            dft_tolerance=self.spec.dft_tolerance,
        )
        group["frequencies_Hz"] = self.frequencies
        names = ("time_s", "field_energy_J", "relative_energy", "relative_dft_change", "consecutive_passes")
        for j, name in enumerate(names):
            group[name] = np.asarray([row[j] for row in self.history])
