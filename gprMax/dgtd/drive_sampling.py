"""Consistent sampling of gated DGTD drives on RK, AB and Verlet clocks."""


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
