"""Describe a receiver array without constructing its per-point receivers."""

import math

import numpy as np

from .utilities.utilities import round_int


def _vector(values):
    return "(" + ", ".join(f"{v:.12g}" if v is not None else "live plane" for v in values) + ")"


def _yee_axis(lo, hi, requested, cell):
    """Mirror RxArray.build's integer ranges and one-cell zero marker."""
    if cell <= 0 or not math.isfinite(cell):
        return None
    indices = (lo / cell, hi / cell, requested / cell)
    if any(abs(v) > np.iinfo(np.int32).max for v in indices):
        return None
    start, stop, step = map(round_int, indices)
    if stop < start or requested < -1e-6 * cell:
        return None
    if start != stop and 1e-6 * cell < requested < (1 - 1e-6) * cell:
        return None
    step = step or 1
    count = 1 + (stop - start) // step
    first = start * cell
    last = (start + (count - 1) * step) * cell
    pitch = step * cell if start != stop else 0.0

    def changed(value, actual):
        return not math.isclose(value, actual, rel_tol=1e-9, abs_tol=1e-10 * cell)

    rounded = changed(lo, first) or changed(hi, stop * cell) or (start != stop and changed(requested, pitch))
    return count, first, last, pitch, rounded


def dg_intervals(lo, hi, step):
    """Count complete intervals and snap roundoff-scale endpoint differences."""
    ratio = (hi - lo) / step
    nearest = round(ratio)
    # A user may supply a float32 pitch and double-precision corners.
    # Limit the tolerance in pitch units even for very large grids.
    tolerance = min(1e-3, 2 * np.finfo(np.float32).eps * max(1, ratio))
    if nearest > 0 and abs(ratio - nearest) <= tolerance:
        return nearest, (hi - lo) / nearest
    return math.floor(ratio), step


def dg_axis(lo, hi, step, i, key, spacing=None):
    """Match dgtd.field_monitors.array_points including its endpoint tolerance."""
    axis = "xyz"[i]
    if hi < lo:
        raise ValueError(f"DGTD {key} needs ordered bounds on {axis}, with p2[{i}] >= p1[{i}]")
    if hi > lo and step == 0 and spacing is not None:
        step = spacing[i]
    if step < 0 or (hi > lo and step == 0):
        raise ValueError(
            f"DGTD {key} has dl[{i}]={step:g} on {axis}. Use positive spacing in metres "
            "on each varying axis and zero on fixed axes."
        )
    if hi == lo:
        return 1, lo, lo, 0.0, False
    intervals = (hi - lo) / step
    if not math.isfinite(intervals):
        return None
    count, pitch = dg_intervals(lo, hi, step)
    return count + 1, lo, lo + count * pitch, pitch, False


def note_array(report, obj, *, dg, spacing, axis, key):
    """Validate DGTD sampling choices and preview the lattice in constant space."""
    def defer():
        report.record(key, "Receiver bounds and spacing will be resolved at build time")

    try:
        values = np.asarray((obj.lower_point, obj.upper_point, obj.dl), dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        if dg:
            raise ValueError(f"DGTD {key} needs numeric xyz triples for p1, p2 and dl") from exc
        return defer()
    if values.shape != (3, 3) or np.isnan(values).any() or not np.isfinite(values[2]).all():
        if dg:
            raise ValueError(f"DGTD {key} needs valid xyz bounds and three finite dl values")
        return defer()
    if not dg and spacing is None:
        return defer()

    settings = report.settings
    rows = []
    for i, (lo, hi, step) in enumerate(values.T.tolist()):
        if i == axis and dg and step != 0:
            raise ValueError(
                f"DGTD {key} cannot step along the invariant {'xyz'[i]} axis. "
                f"Set dl[{i}]=0 (currently {step:g} m)."
            )
        if math.isinf(lo) or math.isinf(hi):
            if dg and i != axis:
                raise ValueError(
                    f"DGTD {key} needs finite bounds on {'xyz'[i]}. "
                    "Use inf only on the invariant axis of a 2D domain."
                )
            if i == axis and math.isinf(lo) and math.isinf(hi):
                # A DG domain may use a nonzero origin. Only the mesh owns
                # its invariant coordinate. Yee uses layer 0 in TM, 1 in TE.
                if dg:
                    rows.append((1, None, None, 0.0, False))
                    continue
                lo = hi = spacing[i] if "TE" in settings.get("DomainMode", "") else 0.0
            elif not dg and axis is not None and i != axis and "Grid cells" in settings:
                if math.isinf(lo):
                    lo = 0.0
                if math.isinf(hi):
                    hi = settings["Grid cells"][i] * spacing[i]
            else:
                return defer()
        row = dg_axis(lo, hi, step, i, key, spacing) if dg else _yee_axis(lo, hi, step, spacing[i])
        if row is None:
            return defer()
        rows.append(row)

    shape, first, last, pitch, changed = zip(*rows)
    description = (
        f"shape={shape}, count={math.prod(shape)}, first={_vector(first)} m, last={_vector(last)} m, "
        f"spacing={_vector(pitch)} m, order=x, y, z (z fastest)"
    )
    rounded = any(changed)
    if rounded:
        description += (
            f", rounded to Yee cells from p1={_vector(values[0])} m, p2={_vector(values[1])} m, "
            f"dl={_vector(values[2])} m"
        )
    report.record(key, description, automatic=rounded)
