"""Consistent sampling of gated DGTD drives on RK, AB and Verlet clocks."""


import numpy as np

from gprMax.ntff.conventions import engineering_dft


class AppliedDrive:
    """Voltage integrated on the solver clock, one mean per completed interval."""

    def __init__(self, obj, dt, step, count):
        self.obj, self.step = obj, step
        self.ticks = round(dt / step)
        self.values = np.zeros(self.ticks * (count - 1))
        self.residual = 0.0

    def record(self, time, value, a=0.0, b=1.0):
        index = round(time / self.step)
        if not 0 <= index < len(self.values):
            return  # A host can advance beyond its last recorded voltage.
        if not a:
            self.values[index] = self.residual = 0.0
        self.residual = a * self.residual + value
        self.values[index] += b * self.residual

    def spectrum(self, frequencies, start, stop):
        # Assign each interval to its completed endpoint, including across checkpoints.
        first = max(start - 1, 0) * self.ticks
        end = max(stop - 1, 0) * self.ticks
        drive = np.zeros(len(frequencies), complex)
        for j in range(first, end, 16384):
            drive += engineering_dft(
                self.values[j:min(j + 16384, end)], frequencies, self.step,
                time_offset=(j + 0.5) * self.step,
            )
        return drive

    def save(self, group, count):
        values = self.values[:(count - 1) * self.ticks]
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite DGTD applied voltage at {group.name!r}")
        trace = group.create_dataset("Vgenerator_applied", data=values)
        trace.attrs.update(
            Units="V", SampleInterval=self.step, TimeSampleOffset=self.step / 2,
            WaveformID=self.obj.waveform_id, InputScale=getattr(self.obj, "_dgtd_scale", 1.0),
        )
        return values


def gated_value(wave, start, stop, dt, time, step=0.0):
    """Instantaneous waveform or mean over a gated AB interval or Verlet shear."""
    if not step:
        return wave.calculate_value(time - start, dt) if start <= time <= stop else 0.0
    # An impulse has a second discontinuity one integration step after onset.
    # Clip both edges before quadrature, even when the gate spans many steps.
    if getattr(wave, "type", None) == "impulse":
        stop = min(stop, start + dt)
    left, right = max(time, start), min(time + step, stop)
    if right <= left:
        return 0.0
    # A two-point Gauss rule integrates a cubic on the active interval.
    midpoint = (left + right) / 2 - start
    radius = (right - left) * (3**0.5 / 6)
    return (right - left) / (2 * step) * (
        wave.calculate_value(midpoint - radius, dt) + wave.calculate_value(midpoint + radius, dt)
    )


def cut_interval(wave, start, stop, dt, interval, step):
    """Return whether the waveform gate clips or excludes this interval."""
    if getattr(wave, "type", None) == "impulse":
        stop = min(stop, start + dt)
    return interval < start or interval + step > stop


def stage_value(wave, start, stop, dt, time, interval=None, *, step=None):
    """Preserve smooth stage values and integrate cut steps on the fine clock."""
    step = dt if step is None else step
    if interval is not None and cut_interval(wave, start, stop, dt, interval, step):
        return gated_value(wave, start, stop, dt, interval, step)
    return gated_value(wave, start, stop, dt, time)
